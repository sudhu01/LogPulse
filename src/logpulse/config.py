"""Central configuration for LogPulse paths, splits, windows, and detector defaults."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field


def _default_project_root() -> Path:
    # src/logpulse/config.py -> repo root
    return Path(__file__).resolve().parents[2]


class BGLSplitConfig(BaseModel):
    """Chronological train/test split for BGL (PLAN.md D1.4)."""

    train_start: datetime = datetime(2005, 7, 1, 0, 0, 0, tzinfo=UTC)
    train_end: datetime = datetime(2005, 9, 30, 23, 59, 59, 999999, tzinfo=UTC)


# Applied in order; each match becomes <*>. No pattern may match across whitespace,
# otherwise template tokens no longer line up with message tokens (see parse/drain.py).
DEFAULT_MASKS: tuple[tuple[str, str], ...] = (
    ("bgl_location", r"\bR\d{2}-M[0-9A-F](?:-[A-Z0-9]{1,3})?(?:-[A-Z])?(?::J\d{2}(?:-U\d{2})?)?\b"),
    ("request_id", r"\breq-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b"),
    ("uuid", r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b"),
    # A comma-separated address list (proxy chains) counts as one variable.
    (
        "ipv4",
        r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?(?:,(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?)*(?![\d.]*\d)",
    ),
    ("hex", r"\b0[xX][0-9a-fA-F]+\b|\b[0-9a-f]{32,}\b|\b(?=[a-f]*\d)[0-9a-f]{8}\b"),
    ("path", r"(?<![\w*>])/(?:[\w.\-+%=:@]|<\*>)+(?:/(?:[\w.\-+%=:@?&]|<\*>)*)*"),
    ("size", r"(?<![A-Za-z0-9_.])\d+(?:\.\d+)?(?=[KMGT]i?B(?![A-Za-z0-9]))"),
    ("number", r"(?<![A-Za-z0-9_])[-+]?\d+(?:\.\d+)?(?![A-Za-z0-9_])"),
)


class IngestConfig(BaseModel):
    chunk_size: int = 200_000
    malformed_sample_size: int = 20


class ParseConfig(BaseModel):
    """Drain3 settings (PLAN.md D1.2). ``sim_th`` is tuned on the Loghub 2k samples."""

    masks: tuple[tuple[str, str], ...] = DEFAULT_MASKS
    depth: int = 4
    # Higher than the usual 0.4-0.5: lower values merge distinct causes and lifecycle states
    # ("VM Paused" / "VM Resumed"), which costs grouping accuracy on both samples.
    sim_th: dict[str, float] = Field(default_factory=lambda: {"bgl": 0.7, "openstack": 0.9})
    max_children: int = 100


class FeatureConfig(BaseModel):
    """Window metrics, matrices, sessions and baselines (PLAN.md D1.3)."""

    scopes: dict[str, tuple[str, ...]] = Field(
        default_factory=lambda: {
            "bgl": ("global", "service", "rack"),
            "openstack": ("global", "service"),
        }
    )
    top_k_templates: int = 200
    rolling_baseline_windows: int = 60  # trailing non-empty windows, current one excluded
    bgl_session_window: str = "1h"
    error_levels: tuple[str, ...] = ("ERROR", "FATAL", "FAILURE", "SEVERE", "CRITICAL")
    error_classes: tuple[str, ...] = ("error", "timeout")


class DetectorDefaults(BaseModel):
    """Default hyperparameters for Day 1 detectors."""

    # RobustZScore
    zscore_threshold: float = 4.0
    zscore_min_events: int = 10
    zscore_min_baseline_windows: int = 5
    zscore_metrics: tuple[str, ...] = (
        "error_rate",
        "n_events",
        "latency_p95",
        "n_new_templates",
    )

    # EWMA
    ewma_lambda: float = 0.3
    ewma_l: float = 3.0
    ewma_min_events: int = 10
    ewma_min_consecutive: int = 2
    ewma_metrics: tuple[str, ...] = ("error_rate", "n_events", "latency_p95")

    # RareTemplate
    rare_frequency_percentile: float = 1.0
    rare_min_score: float = 1.0
    event_class_weights: dict[str, float] = Field(
        default_factory=lambda: {
            "error": 3.0,
            "timeout": 2.5,
            "restart": 2.5,
            "resource": 2.0,
            "slow_request": 1.8,
            "warning": 1.5,
            "info": 0.6,
        }
    )

    # IsolationForest + SHAP
    iforest_n_estimators: int = 300
    iforest_contamination: str | float = "auto"
    iforest_threshold_percentile: float = 99.0
    iforest_top_k_templates: int = 200
    shap_top_k: int = 5

    # MarkovSequence
    markov_smoothing: float = 1.0
    markov_low_prob_epsilon: float = 0.01
    markov_low_prob_weight: float = 0.5
    markov_threshold_percentile: float = 95.0
    markov_min_seq_len: int = 2

    # Ensemble
    ensemble_min_score: float = 0.5


class PredictorConfig(BaseModel):
    """Configuration for the Day 2 Failure Predictor (PLAN.md D2.4)."""

    horizons_minutes: tuple[int, ...] = (15, 30, 60)
    default_horizon_minutes: int = 30
    window_size: str = "5m"
    scopes: dict[str, tuple[str, ...]] = Field(
        default_factory=lambda: {
            "bgl": ("global", "rack", "service"),
            "openstack": ("global", "service"),
        }
    )
    # Non-label operational burst definition (used strictly without labels.parquet)
    burst_min_detectors: int = 2
    burst_min_errors: int = 10
    burst_min_error_rate: float = 0.15
    # Ground-truth BGL alert burst definition (used ONLY in logpulse.eval)
    eval_alert_burst_min_alerts: int = 10
    # Feature engineering & model hyperparameters
    top_precursor_templates: int = 20
    max_iter: int = 150
    max_leaf_nodes: int = 31
    learning_rate: float = 0.06
    min_samples_leaf: int = 20
    l2_regularization: float = 1.0
    default_alarm_threshold: float = 0.5
    shap_top_k: int = 5
    max_shap_rows: int = 400


class LogPulseConfig(BaseModel):
    """Single configuration object imported across LogPulse modules."""

    project_root: Path = Field(default_factory=_default_project_root)
    seed: int = 42
    window_sizes: tuple[str, ...] = ("1m", "5m", "1h")
    default_window_size: str = "5m"
    bgl_split: BGLSplitConfig = Field(default_factory=BGLSplitConfig)
    detectors: DetectorDefaults = Field(default_factory=DetectorDefaults)
    predictor: PredictorConfig = Field(default_factory=PredictorConfig)
    datasets: tuple[str, ...] = ("bgl", "openstack")
    ingest: IngestConfig = Field(default_factory=IngestConfig)
    parse: ParseConfig = Field(default_factory=ParseConfig)
    features: FeatureConfig = Field(default_factory=FeatureConfig)

    @property
    def data_dir(self) -> Path:
        return self.project_root / "data"

    @property
    def interim_dir(self) -> Path:
        return self.data_dir / "interim"

    @property
    def samples_dir(self) -> Path:
        return self.raw_dir / "samples"

    def table_path(self, table: str, dataset: str) -> Path:
        """Canonical location of a processed table written by the data pipeline."""
        return self.processed_dir / table / f"dataset={dataset}" / f"{table}.parquet"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def artifacts_dir(self) -> Path:
        return self.project_root / "artifacts"

    @property
    def models_dir(self) -> Path:
        return self.artifacts_dir / "models"

    @property
    def reports_dir(self) -> Path:
        return self.artifacts_dir / "reports"

    @property
    def runs_dir(self) -> Path:
        return self.project_root / "runs"

    @property
    def evidence_dir(self) -> Path:
        return self.processed_dir / "evidence"

    @property
    def graph_path(self) -> Path:
        return self.processed_dir / "graph.pkl"

    def ensure_dirs(self) -> None:
        for path in (
            self.processed_dir,
            self.evidence_dir,
            self.models_dir,
            self.reports_dir,
            self.runs_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def resolve_table_path(self, table: str, dataset: str | None = None) -> Path | None:
        """Resolve a processed Parquet table across flat or per-dataset layouts.

        Checks:
          1. data/processed/<dataset>/<table>.parquet
          2. data/processed/<table>_<dataset>.parquet
          3. data/processed/<table>/dataset=<dataset>
          4. data/processed/<table>.parquet
        """
        candidates: list[Path] = []
        if dataset:
            candidates.extend(
                [
                    self.processed_dir / dataset / f"{table}.parquet",
                    self.processed_dir / f"{table}_{dataset}.parquet",
                    self.processed_dir / table / f"dataset={dataset}",
                ]
            )
        candidates.append(self.processed_dir / f"{table}.parquet")
        candidates.append(self.processed_dir / table)

        for path in candidates:
            if path.exists():
                return path
        return None


def get_config(project_root: Path | None = None) -> LogPulseConfig:
    if project_root is not None:
        return LogPulseConfig(project_root=project_root)
    return config


config = LogPulseConfig()
