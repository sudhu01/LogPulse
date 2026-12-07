"""Verify bit-for-bit parity and benchmark Rust vs Python parser backends.

Writes all temporary outputs to a scratch directory so `data/processed/` and
`artifacts/reports/` remain untouched (safe to run alongside Isolation Forest + SHAP training).
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import pyarrow.parquet as pq

from logpulse.config import LogPulseConfig, config
from logpulse.ingest.writer import interim_path
from logpulse.parse.masking import Masker, rust_available
from logpulse.parse.templates import parse_dataset
from logpulse.parse.validate import validate


def _clone_cfg_with_tmp_outputs(base_cfg: LogPulseConfig, tmp_root: Path) -> LogPulseConfig:
    """Create a config reading raw/interim data from the repo but writing processed/reports to tmp."""

    class _IsolatedConfig(LogPulseConfig):
        @property
        def raw_dir(self) -> Path:
            return base_cfg.raw_dir

        @property
        def interim_dir(self) -> Path:
            return base_cfg.interim_dir

        @property
        def processed_dir(self) -> Path:
            return tmp_root / "processed"

        @property
        def reports_dir(self) -> Path:
            return tmp_root / "reports"

    return _IsolatedConfig(project_root=base_cfg.project_root)


def verify_validation_parity() -> dict:
    results = {}
    for dataset in ("bgl", "openstack"):
        py_res = validate(dataset, backend="python")
        rs_res = validate(dataset, backend="rust")
        assert py_res == rs_res, (
            f"Validation mismatch on {dataset}:\nPython: {py_res}\nRust: {rs_res}"
        )
        results[dataset] = {
            "grouping_accuracy": rs_res["grouping_accuracy"],
            "templates_found": rs_res["templates_found"],
            "templates_truth": rs_res["templates_truth"],
            "exact_match": True,
        }
    return results


def verify_full_masking_parity(dataset: str, cfg: LogPulseConfig) -> dict:
    """Verify 100% identical masking on every distinct raw message in the dataset."""
    source = pq.ParquetFile(interim_path(cfg, dataset))
    py_masker = Masker(cfg.parse.masks, backend="python")
    rs_masker = Masker(cfg.parse.masks, backend="rust")

    seen: set[str] = set()
    mismatches: list[tuple[str, str, str]] = []
    for batch in source.iter_batches(batch_size=200_000, columns=["message"]):
        for msg in batch.column(0).to_pylist():
            if msg in seen:
                continue
            seen.add(msg)
            p = py_masker(msg)
            r = rs_masker(msg)
            if p != r:
                mismatches.append((msg, p, r))
                if len(mismatches) >= 10:
                    break
        if len(mismatches) >= 10:
            break
    return {
        "distinct_raw_checked": len(seen),
        "mismatches": mismatches,
    }


def compare_parquet_outputs(py_dir: Path, rs_dir: Path, dataset: str) -> dict:
    py_events = pq.read_table(
        py_dir / "processed" / "events" / f"dataset={dataset}" / "events.parquet",
        columns=["event_id", "template_id", "params"],
    )
    rs_events = pq.read_table(
        rs_dir / "processed" / "events" / f"dataset={dataset}" / "events.parquet",
        columns=["event_id", "template_id", "params"],
    )
    assert py_events.num_rows == rs_events.num_rows, (
        f"row count mismatch: {py_events.num_rows} vs {rs_events.num_rows}"
    )
    tids_equal = py_events.column("template_id").equals(rs_events.column("template_id"))
    params_equal = py_events.column("params").equals(rs_events.column("params"))

    py_tpl = pq.read_table(
        py_dir / "processed" / "templates" / f"dataset={dataset}" / "templates.parquet"
    )
    rs_tpl = pq.read_table(
        rs_dir / "processed" / "templates" / f"dataset={dataset}" / "templates.parquet"
    )
    templates_equal = py_tpl.equals(rs_tpl)

    # Also verify full events schema matches
    py_schema = pq.read_schema(
        py_dir / "processed" / "events" / f"dataset={dataset}" / "events.parquet"
    )
    rs_schema = pq.read_schema(
        rs_dir / "processed" / "events" / f"dataset={dataset}" / "events.parquet"
    )
    schema_names_equal = py_schema.names == rs_schema.names
    schema_types_equal = [f.type for f in py_schema] == [f.type for f in rs_schema]

    return {
        "rows": rs_events.num_rows,
        "template_ids_identical": tids_equal,
        "params_identical": params_equal,
        "templates_table_identical": templates_equal,
        "schema_names_identical": schema_names_equal,
        "schema_types_identical": schema_types_equal,
    }


def main() -> None:
    assert rust_available(), "logpulse_parse_rs is not installed in this Python environment!"

    print("1. Checking Loghub 2k validation parity (Rust vs Python)...")
    val = verify_validation_parity()
    print(json.dumps(val, indent=2))

    report: dict = {"validation": val, "datasets": {}}

    with tempfile.TemporaryDirectory(prefix="logpulse_bench_") as tmp_str:
        tmp = Path(tmp_str)
        for dataset in ("openstack", "bgl"):
            print(f"\n=== Dataset: {dataset} ===")

            print("  Checking 100% distinct-message masking parity...")
            t0 = time.perf_counter()
            mask_parity = verify_full_masking_parity(dataset, config)
            print(
                f"  Checked {mask_parity['distinct_raw_checked']:,} distinct raw messages "
                f"in {time.perf_counter() - t0:.2f}s -> {len(mask_parity['mismatches'])} mismatches"
            )
            if mask_parity["mismatches"]:
                for msg, p, r in mask_parity["mismatches"][:5]:
                    print(f"    MSG: {msg!r}\n    PY : {p!r}\n    RS : {r!r}")
                raise AssertionError(f"Masking mismatch found on {dataset}!")

            py_out = tmp / f"{dataset}_py"
            rs_out = tmp / f"{dataset}_rs"
            py_cfg = _clone_cfg_with_tmp_outputs(config, py_out)
            rs_cfg = _clone_cfg_with_tmp_outputs(config, rs_out)

            print("  Running Python backend...")
            py_stats = parse_dataset(dataset, py_cfg, backend="python")
            print(
                f"    Python: total={py_stats['seconds']:.3f}s, "
                f"mine={py_stats['mine_seconds']:.3f}s, "
                f"templates={py_stats['templates']}, "
                f"distinct_masked={py_stats['distinct_masked_messages']}, "
                f"hit_rate={py_stats['cache_hit_rate']:.6f}"
            )

            print("  Running Rust backend...")
            rs_stats = parse_dataset(dataset, rs_cfg, backend="rust")
            print(
                f"    Rust  : total={rs_stats['seconds']:.3f}s, "
                f"mine={rs_stats['mine_seconds']:.3f}s, "
                f"templates={rs_stats['templates']}, "
                f"distinct_masked={rs_stats['distinct_masked_messages']}, "
                f"hit_rate={rs_stats['cache_hit_rate']:.6f}"
            )

            print("  Verifying bit-for-bit Parquet output parity...")
            parity = compare_parquet_outputs(py_out, rs_out, dataset)
            print(f"    Parity: {parity}")
            assert all(
                parity[k]
                for k in (
                    "template_ids_identical",
                    "params_identical",
                    "templates_table_identical",
                    "schema_names_identical",
                    "schema_types_identical",
                )
            ), f"Parquet parity failed on {dataset}: {parity}"

            speedup_total = py_stats["seconds"] / rs_stats["seconds"]
            speedup_mine = py_stats["mine_seconds"] / rs_stats["mine_seconds"]
            print(
                f"  >>> SPEEDUP ({dataset}): {speedup_total:.2f}x total "
                f"({speedup_mine:.2f}x mining)"
            )

            report["datasets"][dataset] = {
                "masking_distinct_checked": mask_parity["distinct_raw_checked"],
                "python": py_stats,
                "rust": rs_stats,
                "parity": parity,
                "speedup_total": round(speedup_total, 2),
                "speedup_mine": round(speedup_mine, 2),
            }

    print("\n=== SUMMARY JSON ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
