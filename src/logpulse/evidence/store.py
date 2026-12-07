"""JSONL-backed evidence store with ID minting and citation verification (D1.6.1-6.2)."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import duckdb
import networkx as nx

from logpulse.evidence.grounding import (
    MetricLookupFn,
    PredictionLookupFn,
    audit_prose_grounding,
    verify_metric_citations,
    verify_prediction_citations,
)
from logpulse.evidence.models import (
    Anomaly,
    Finding,
    TimeWindow,
    VerificationCheck,
    VerificationResult,
)

_DATASET_PREFIX_MAP: dict[str, str] = {
    "bgl": "bgl",
    "openstack": "os",
}

_ANOMALY_ID_RE = re.compile(r"^A-([a-z0-9_]+)-(\d+)$")
_FINDING_ID_RE = re.compile(r"^F-(\d+)$")

EventLookupFn = Callable[[list[int], str | None], dict[int, dict[str, Any]]]


def dataset_id_prefix(dataset: str) -> str:
    key = dataset.lower().strip()
    return _DATASET_PREFIX_MAP.get(key, re.sub(r"[^a-z0-9_]", "", key) or "ds")


class EvidenceStore:
    """JSONL store for anomalies and findings with deterministic ID minting."""

    def __init__(self, base_dir: Path | str) -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.anomalies_path = self.base_dir / "anomalies.jsonl"
        self.findings_path = self.base_dir / "findings.jsonl"

        self._anomalies: dict[str, Anomaly] = {}
        self._findings: dict[str, Finding] = {}
        self._anomaly_counters: dict[str, int] = {}
        self._finding_counter: int = 0

        self._load()

    def _load(self) -> None:
        if self.anomalies_path.exists():
            with self.anomalies_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    anom = Anomaly.model_validate_json(line)
                    self._anomalies[anom.anomaly_id] = anom
                    self._update_anomaly_counter(anom.anomaly_id)

        if self.findings_path.exists():
            with self.findings_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    finding = Finding.model_validate_json(line)
                    self._findings[finding.finding_id] = finding
                    self._update_finding_counter(finding.finding_id)

    def _update_anomaly_counter(self, anomaly_id: str) -> None:
        m = _ANOMALY_ID_RE.match(anomaly_id)
        if m:
            prefix, num_str = m.group(1), m.group(2)
            num = int(num_str)
            self._anomaly_counters[prefix] = max(self._anomaly_counters.get(prefix, 0), num)

    def _update_finding_counter(self, finding_id: str) -> None:
        m = _FINDING_ID_RE.match(finding_id)
        if m:
            self._finding_counter = max(self._finding_counter, int(m.group(1)))

    def mint_anomaly_id(self, dataset: str) -> str:
        prefix = dataset_id_prefix(dataset)
        next_num = self._anomaly_counters.get(prefix, 0) + 1
        self._anomaly_counters[prefix] = next_num
        return f"A-{prefix}-{next_num:06d}"

    def mint_finding_id(self) -> str:
        self._finding_counter += 1
        return f"F-{self._finding_counter:04d}"

    def _rewrite_anomalies(self) -> None:
        tmp = self.anomalies_path.with_suffix(".jsonl.tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            for anom in self._anomalies.values():
                fh.write(anom.model_dump_json() + "\n")
        tmp.replace(self.anomalies_path)

    def _rewrite_findings(self) -> None:
        tmp = self.findings_path.with_suffix(".jsonl.tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            for finding in self._findings.values():
                fh.write(finding.model_dump_json() + "\n")
        tmp.replace(self.findings_path)

    # ---- Anomaly operations ----

    def add_anomaly(self, anomaly: Anomaly) -> Anomaly:
        if not anomaly.anomaly_id:
            anomaly = anomaly.model_copy(update={"anomaly_id": self.mint_anomaly_id(anomaly.dataset)})
        else:
            self._update_anomaly_counter(anomaly.anomaly_id)
        self._anomalies[anomaly.anomaly_id] = anomaly
        with self.anomalies_path.open("a", encoding="utf-8") as fh:
            fh.write(anomaly.model_dump_json() + "\n")
        return anomaly

    def add_anomalies(self, anomalies: Iterable[Anomaly]) -> list[Anomaly]:
        saved: list[Anomaly] = []
        with self.anomalies_path.open("a", encoding="utf-8") as fh:
            for anom in anomalies:
                if not anom.anomaly_id:
                    anom = anom.model_copy(update={"anomaly_id": self.mint_anomaly_id(anom.dataset)})
                else:
                    self._update_anomaly_counter(anom.anomaly_id)
                self._anomalies[anom.anomaly_id] = anom
                fh.write(anom.model_dump_json() + "\n")
                saved.append(anom)
        return saved

    def replace_anomalies(
        self,
        dataset: str,
        anomalies: Iterable[Anomaly],
        *,
        detector: str | None = None,
    ) -> list[Anomaly]:
        """Replace anomalies for a dataset (or specific detector within dataset) and persist."""
        kept: dict[str, Anomaly] = {}
        for aid, existing in self._anomalies.items():
            if existing.dataset == dataset and (detector is None or existing.detector == detector):
                continue
            kept[aid] = existing

        self._anomalies = kept
        # Recompute counter for this dataset prefix when replacing all anomalies for the dataset
        prefix = dataset_id_prefix(dataset)
        if detector is None:
            self._anomaly_counters[prefix] = 0
            for aid in self._anomalies:
                self._update_anomaly_counter(aid)

        saved: list[Anomaly] = []
        for anom in anomalies:
            if not anom.anomaly_id:
                anom = anom.model_copy(update={"anomaly_id": self.mint_anomaly_id(anom.dataset)})
            else:
                self._update_anomaly_counter(anom.anomaly_id)
            self._anomalies[anom.anomaly_id] = anom
            saved.append(anom)

        self._rewrite_anomalies()
        return saved

    def get_anomaly(self, anomaly_id: str) -> Anomaly | None:
        return self._anomalies.get(anomaly_id)

    def list_anomalies(
        self,
        *,
        dataset: str | None = None,
        detector: str | None = None,
        min_score: float | None = None,
        scope_type: str | None = None,
        scope_id: str | None = None,
        time_window: TimeWindow | None = None,
        limit: int | None = None,
    ) -> list[Anomaly]:
        results: list[Anomaly] = []
        for anom in self._anomalies.values():
            if dataset is not None and anom.dataset != dataset:
                continue
            if detector is not None and anom.detector != detector and detector not in anom.detectors:
                continue
            if min_score is not None and anom.score < min_score:
                continue
            if scope_type is not None and anom.scope.type != scope_type:
                continue
            if scope_id is not None and anom.scope.id != scope_id:
                continue
            if time_window is not None and not anom.window.overlaps(time_window):
                continue
            results.append(anom)

        results.sort(key=lambda a: (a.score, a.window.start.timestamp()), reverse=True)
        if limit is not None:
            return results[:limit]
        return results

    # ---- Finding operations ----

    def add_finding(self, finding: Finding) -> Finding:
        if not finding.finding_id:
            finding = finding.model_copy(update={"finding_id": self.mint_finding_id()})
        else:
            self._update_finding_counter(finding.finding_id)
        self._findings[finding.finding_id] = finding
        with self.findings_path.open("a", encoding="utf-8") as fh:
            fh.write(finding.model_dump_json() + "\n")
        return finding

    def get_finding(self, finding_id: str) -> Finding | None:
        return self._findings.get(finding_id)

    def list_findings(
        self,
        *,
        dataset: str | None = None,
        status: Literal["proposed", "verified", "rejected"] | None = None,
        limit: int | None = None,
    ) -> list[Finding]:
        results: list[Finding] = []
        for f in self._findings.values():
            if dataset is not None and f.dataset != dataset:
                continue
            if status is not None and f.status != status:
                continue
            results.append(f)
        results.sort(key=lambda f: f.created_at, reverse=True)
        if limit is not None:
            return results[:limit]
        return results

    def update_finding_status(
        self,
        finding_id: str,
        status: Literal["proposed", "verified", "rejected"],
        verifier_notes: str = "",
    ) -> Finding:
        finding = self._findings.get(finding_id)
        if finding is None:
            raise KeyError(f"Finding {finding_id} not found")
        updated = finding.model_copy(update={"status": status, "verifier_notes": verifier_notes})
        self._findings[finding_id] = updated
        self._rewrite_findings()
        return updated


def build_parquet_event_lookup(events_path: Path | str) -> EventLookupFn:
    """Create a read-only DuckDB lookup over events.parquet (never touches labels)."""
    path = Path(events_path)
    glob_target = str(path / "**" / "*.parquet") if path.is_dir() else str(path)

    def _lookup(event_ids: list[int], dataset: str | None = None) -> dict[int, dict[str, Any]]:
        if not event_ids or not path.exists():
            return {}
        con = duckdb.connect(":memory:")
        try:
            ids_list = [int(i) for i in event_ids]
            # Discover columns dynamically so optional fields never break queries,
            # while explicitly excluding any column named 'label'.
            desc = con.execute(
                f"DESCRIBE SELECT * FROM read_parquet('{glob_target.replace(chr(92), '/')}')"
            ).fetchall()
            cols = [row[0] for row in desc if row[0].lower() != "label"]
            wanted = [c for c in ("event_id", "dataset", "ts", "service", "host", "level", "template_id") if c in cols]
            select_sql = ", ".join(wanted)
            params: list[Any] = [ids_list]
            where_sql = "event_id = ANY(?)"
            if dataset is not None and "dataset" in cols:
                where_sql += " AND dataset = ?"
                params.append(dataset)
            query = (
                f"SELECT {select_sql} FROM read_parquet('{glob_target.replace(chr(92), '/')}') "
                f"WHERE {where_sql}"
            )
            rows = con.execute(query, params).fetchall()
            out: dict[int, dict[str, Any]] = {}
            for row in rows:
                record = dict(zip(wanted, row, strict=True))
                out[int(record["event_id"])] = record
            return out
        finally:
            con.close()

    return _lookup


def _extract_stored_value(anomaly: Anomaly, field_path: str) -> float | None:
    """Resolve a CitedValue.field path against an Anomaly object."""
    if field_path in ("score", "threshold", "raw_score"):
        val = getattr(anomaly, field_path, None)
        return float(val) if val is not None else None

    if field_path.startswith("attribution:"):
        parts = field_path.split(":")
        # Allow feature names containing ':' such as 'tpl:E142' by taking last token as attr_field
        if len(parts) < 3:
            return None
        attr_field = parts[-1]
        feature_name = ":".join(parts[1:-1])
        for attr in anomaly.attributions:
            if attr.feature == feature_name:
                val = getattr(attr, attr_field, None)
                return float(val) if val is not None else None
        return None

    if field_path.startswith("metadata:"):
        key = field_path[len("metadata:") :]
        val = anomaly.metadata.get(key)
        if isinstance(val, (int, float)):
            return float(val)
        return None

    return None


def _values_match(actual: float, expected: float, tolerance: float) -> bool:
    if math.isnan(actual) or math.isnan(expected):
        return False
    abs_diff = abs(actual - expected)
    rel_limit = tolerance * max(abs(actual), abs(expected), 1.0)
    return abs_diff <= max(tolerance, rel_limit)


def _parse_ts(val: Any) -> datetime | None:
    if val is None:
        return None
    if isinstance(val, datetime):
        return val.replace(tzinfo=UTC) if val.tzinfo is None else val.astimezone(UTC)
    if isinstance(val, str):
        dt = datetime.fromisoformat(val.replace("Z", "+00:00"))
        return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    return None


def verify_finding(
    finding: Finding | str,
    store: EvidenceStore,
    *,
    events_lookup: EventLookupFn | None = None,
    events_path: Path | str | None = None,
    con: duckdb.DuckDBPyConnection | None = None,
    graph: nx.MultiDiGraph | None = None,
    prediction_lookup: PredictionLookupFn | None = None,
    metric_lookup: MetricLookupFn | None = None,
    check_prose: bool = True,
    time_slack_seconds: float = 0.0,
) -> VerificationResult:
    """Verify every citation and prose claim in a finding against stored evidence (never touches labels).

    Checks:
      1. Finding cites at least one anomaly_id, log_id, prediction_citation, or metric_citation.
      2. Every cited anomaly_id exists in the store.
      3. Every cited log_id exists in events (or in cited anomalies if no event store is provided).
      4. Every cited quantitative value matches the stored anomaly value within tolerance.
      5. Time ranges overlap (between cited anomalies, finding.time_window, and cited log timestamps).
      6. Every structured prediction_citation matches `predictions.parquet` (when present).
      7. Every structured metric_citation matches `window_metrics.parquet` (when present).
      8. Deterministic prose & store grounding checks over `title` + `claim` (when `check_prose=True`).
    """
    if isinstance(finding, str):
        loaded = store.get_finding(finding)
        if loaded is None:
            return VerificationResult(
                finding_id=finding,
                valid=False,
                checks=[
                    VerificationCheck(
                        name="finding_exists",
                        passed=False,
                        detail=f"Finding {finding} does not exist in store.",
                    )
                ],
                issues=[f"Finding {finding} does not exist in store."],
                summary=f"Verification failed: finding {finding} not found.",
            )
        finding_obj = loaded
    else:
        finding_obj = finding

    if events_lookup is None and events_path is not None:
        events_lookup = build_parquet_event_lookup(events_path)

    checks: list[VerificationCheck] = []
    issues: list[str] = []

    # 1. Non-empty evidence
    has_citations = bool(
        finding_obj.anomaly_ids
        or finding_obj.log_ids
        or finding_obj.prediction_citations
        or finding_obj.metric_citations
    )
    checks.append(
        VerificationCheck(
            name="has_citations",
            passed=has_citations,
            detail=(
                f"Cites {len(finding_obj.anomaly_ids)} anomaly IDs, {len(finding_obj.log_ids)} log IDs, "
                f"{len(finding_obj.prediction_citations)} prediction citations, and "
                f"{len(finding_obj.metric_citations)} metric citations."
                if has_citations
                else "Finding cites no anomaly_ids, log_ids, prediction_citations, or metric_citations."
            ),
        )
    )
    if not has_citations:
        issues.append("Finding has no anomaly_ids, log_ids, prediction_citations, or metric_citations.")

    # 2. Cited anomaly IDs exist
    resolved_anomalies: dict[str, Anomaly] = {}
    missing_anomalies: list[str] = []
    for aid in finding_obj.anomaly_ids:
        anom = store.get_anomaly(aid)
        if anom is None:
            missing_anomalies.append(aid)
        else:
            resolved_anomalies[aid] = anom

    anomalies_ok = len(missing_anomalies) == 0
    checks.append(
        VerificationCheck(
            name="anomalies_exist",
            passed=anomalies_ok,
            detail=(
                f"All {len(resolved_anomalies)} cited anomaly IDs exist."
                if anomalies_ok
                else f"Missing anomaly IDs: {missing_anomalies}"
            ),
        )
    )
    if not anomalies_ok:
        issues.append(f"Fabricated or missing anomaly_ids: {missing_anomalies}")

    # 3. Cited log IDs exist
    resolved_events: dict[int, dict[str, Any]] = {}
    missing_logs: list[int] = []
    if finding_obj.log_ids:
        if events_lookup is not None:
            inferred_ds = finding_obj.dataset
            if inferred_ds is None and resolved_anomalies:
                ds_set = {a.dataset for a in resolved_anomalies.values()}
                if len(ds_set) == 1:
                    inferred_ds = next(iter(ds_set))
            resolved_events = events_lookup(finding_obj.log_ids, inferred_ds)
            missing_logs = [lid for lid in finding_obj.log_ids if lid not in resolved_events]
        else:
            # Fallback when no event parquet is attached: verify log_ids appear on cited anomalies
            known_log_ids: set[int] = set()
            for anom in resolved_anomalies.values():
                known_log_ids.update(anom.log_ids)
            missing_logs = [lid for lid in finding_obj.log_ids if lid not in known_log_ids]

    logs_ok = len(missing_logs) == 0
    checks.append(
        VerificationCheck(
            name="logs_exist",
            passed=logs_ok,
            detail=(
                f"All {len(finding_obj.log_ids)} cited log IDs verified."
                if logs_ok
                else f"Missing or unverified log IDs: {missing_logs}"
            ),
        )
    )
    if not logs_ok:
        issues.append(f"Fabricated or missing log_ids: {missing_logs}")

    # 4. Cited quantitative values match stored values
    value_mismatches: list[str] = []
    for cv in finding_obj.cited_values:
        anom = store.get_anomaly(cv.anomaly_id)
        if anom is None:
            value_mismatches.append(f"{cv.anomaly_id}.{cv.field}: anomaly does not exist")
            continue
        actual = _extract_stored_value(anom, cv.field)
        if actual is None:
            value_mismatches.append(f"{cv.anomaly_id}.{cv.field}: field not found on anomaly")
            continue
        if not _values_match(actual, cv.expected, cv.tolerance):
            value_mismatches.append(
                f"{cv.anomaly_id}.{cv.field}: cited {cv.expected} != stored {actual:.6g}"
            )

    values_ok = len(value_mismatches) == 0
    checks.append(
        VerificationCheck(
            name="cited_values_match",
            passed=values_ok,
            detail=(
                f"All {len(finding_obj.cited_values)} cited values match stored evidence."
                if values_ok
                else "; ".join(value_mismatches)
            ),
        )
    )
    if not values_ok:
        issues.extend(value_mismatches)

    # 5. Time range overlap checks
    time_issues: list[str] = []
    anom_list = list(resolved_anomalies.values())

    if finding_obj.time_window is not None:
        for anom in anom_list:
            if not anom.window.overlaps(finding_obj.time_window, slack_seconds=time_slack_seconds):
                time_issues.append(
                    f"Anomaly {anom.anomaly_id} window [{anom.window.start.isoformat()}, "
                    f"{anom.window.end.isoformat()}] does not overlap finding time_window "
                    f"[{finding_obj.time_window.start.isoformat()}, {finding_obj.time_window.end.isoformat()}]"
                )
    elif len(anom_list) > 1:
        # When multiple anomalies are cited together in one finding without an explicit window,
        # verify the cluster forms a connected overlap graph (each anomaly overlaps at least one other).
        for i, a in enumerate(anom_list):
            if not any(
                a.window.overlaps(b.window, slack_seconds=time_slack_seconds)
                for j, b in enumerate(anom_list)
                if i != j
            ):
                time_issues.append(
                    f"Anomaly {a.anomaly_id} window [{a.window.start.isoformat()}, "
                    f"{a.window.end.isoformat()}] does not overlap any other cited anomaly."
                )

    # Check cited log timestamps against finding.time_window or cited anomaly windows
    if resolved_events:
        reference_windows: list[TimeWindow] = []
        if finding_obj.time_window is not None:
            reference_windows.append(finding_obj.time_window)
        reference_windows.extend(a.window for a in anom_list)
        if reference_windows:
            for lid, ev in resolved_events.items():
                ts = _parse_ts(ev.get("ts"))
                if ts is None:
                    continue
                if not any(w.contains(ts, slack_seconds=time_slack_seconds) for w in reference_windows):
                    time_issues.append(
                        f"Log {lid} timestamp {ts.isoformat()} falls outside cited anomaly/finding time windows."
                    )

    time_ok = len(time_issues) == 0
    checks.append(
        VerificationCheck(
            name="time_ranges_overlap",
            passed=time_ok,
            detail=(
                "All cited anomaly and log time ranges overlap consistently."
                if time_ok
                else "; ".join(time_issues)
            ),
        )
    )
    if not time_ok:
        issues.extend(time_issues)

    # 6. Structured prediction citations
    pred_check, pred_issues = verify_prediction_citations(
        finding_obj.prediction_citations,
        con=con,
        prediction_lookup=prediction_lookup,
    )
    if pred_check is not None:
        checks.append(
            VerificationCheck(
                name=pred_check.name,
                passed=pred_check.passed,
                detail=pred_check.detail,
            )
        )
        issues.extend(pred_issues)

    # 7. Structured metric citations
    met_check, met_issues = verify_metric_citations(
        finding_obj.metric_citations,
        con=con,
        metric_lookup=metric_lookup,
    )
    if met_check is not None:
        checks.append(
            VerificationCheck(
                name=met_check.name,
                passed=met_check.passed,
                detail=met_check.detail,
            )
        )
        issues.extend(met_issues)

    # 8. Deterministic prose & store grounding over title + claim
    if check_prose:
        inferred_ds = finding_obj.dataset
        if inferred_ds is None and resolved_anomalies:
            ds_set = {a.dataset for a in resolved_anomalies.values()}
            if len(ds_set) == 1:
                inferred_ds = next(iter(ds_set))
        prose_text = "\n".join(p for p in (finding_obj.title, finding_obj.claim) if p)
        prose_ref_win = finding_obj.time_window
        if prose_ref_win is None and anom_list:
            prose_ref_win = TimeWindow(
                start=min(a.window.start for a in anom_list),
                end=max(a.window.end for a in anom_list),
            )
        prose_res = audit_prose_grounding(
            prose_text,
            store=store,
            con=con,
            graph=graph,
            events_lookup=events_lookup,
            dataset=inferred_ds,
            reference_window=prose_ref_win,
            self_finding_id=finding_obj.finding_id or None,
        )
        for gc in prose_res.checks:
            checks.append(VerificationCheck(name=gc.name, passed=gc.passed, detail=gc.detail))
        issues.extend(prose_res.issues)

    valid = len(issues) == 0
    summary = (
        f"Finding {finding_obj.finding_id} verified ({len(checks)}/{len(checks)} checks passed)."
        if valid
        else f"Finding {finding_obj.finding_id} rejected: {len(issues)} issue(s) found."
    )
    return VerificationResult(
        finding_id=finding_obj.finding_id,
        valid=valid,
        checks=checks,
        issues=issues,
        summary=summary,
    )
