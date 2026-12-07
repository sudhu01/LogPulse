"""Parser check against Loghub's hand-labelled 2k samples (grouping accuracy)."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from collections.abc import Hashable, Iterable, Sequence

from logpulse.config import LogPulseConfig, config
from logpulse.parse.drain import DrainParser
from logpulse.parse.masking import Backend

SAMPLE_NAMES = {"bgl": "BGL", "openstack": "OpenStack"}


def grouping_accuracy(predicted: Sequence[Hashable], truth: Sequence[Hashable]) -> float:
    """Share of messages whose predicted group has exactly the members of its true group."""
    if len(predicted) != len(truth):
        raise ValueError("predicted and truth must have the same length")
    if not truth:
        return 0.0
    predicted_groups: dict[Hashable, set[int]] = defaultdict(set)
    truth_groups: dict[Hashable, set[int]] = defaultdict(set)
    for index, (p, t) in enumerate(zip(predicted, truth, strict=True)):
        predicted_groups[p].add(index)
        truth_groups[t].add(index)
    exact = {frozenset(members) for members in truth_groups.values()}
    correct = sum(len(m) for m in predicted_groups.values() if frozenset(m) in exact)
    return correct / len(truth)


def load_sample(dataset: str, cfg: LogPulseConfig | None = None) -> tuple[list[str], list[str]]:
    cfg = cfg or config
    path = cfg.samples_dir / f"{SAMPLE_NAMES[dataset]}_2k.log_structured.csv"
    with open(path, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [r["Content"] for r in rows], [r["EventId"] for r in rows]


def validate(
    dataset: str,
    cfg: LogPulseConfig | None = None,
    sim_th: float | None = None,
    *,
    backend: Backend = "auto",
) -> dict:
    messages, truth = load_sample(dataset, cfg)
    parser = DrainParser(dataset, cfg, sim_th=sim_th, backend=backend)
    predicted = [parser.add(m) for m in messages]

    # Worst groups: which ground-truth templates were split or merged.
    by_truth: dict[str, Counter] = defaultdict(Counter)
    for p, t in zip(predicted, truth, strict=True):
        by_truth[t][p] += 1
    predicted_sizes = Counter(predicted)
    templates = parser.templates()
    errors = []
    for event_id, clusters in by_truth.items():
        exact = len(clusters) == 1 and predicted_sizes[next(iter(clusters))] == sum(clusters.values())
        if not exact:
            errors.append(
                {
                    "event_id": event_id,
                    "messages": sum(clusters.values()),
                    "kind": "split" if len(clusters) > 1 else "merged",
                    "templates": [templates[c] for c, _ in clusters.most_common(3)],
                }
            )
    errors.sort(key=lambda e: -e["messages"])

    return {
        "dataset": dataset,
        "grouping_accuracy": grouping_accuracy(predicted, truth),
        "templates_found": len(set(predicted)),
        "templates_truth": len(set(truth)),
        "sim_th": parser.miner.drain.sim_th,
        "errors": errors,
    }


def validate_datasets(datasets: Iterable[str], cfg: LogPulseConfig | None = None) -> list[dict]:
    cfg = cfg or config
    results = [validate(d, cfg) for d in datasets]
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    for result in results:
        path = cfg.reports_dir / f"parser_validation_{result['dataset']}.json"
        path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return results
