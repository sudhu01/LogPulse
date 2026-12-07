"""SHAP TreeExplainer for IsolationForest window anomaly detector (D1.4.5)."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import shap

from logpulse.evidence.models import Attribution

_TPL_FEATURE_RE = re.compile(r"^(?:tpl[:_](?:E)?|t)(\d+)$", re.IGNORECASE)


def parse_template_id_from_feature(feature_name: str) -> int | None:
    """Extract numeric template_id from feature names like 't142', 'tpl:142', 'tpl:E142', or 'tpl_142'."""
    m = _TPL_FEATURE_RE.match(feature_name.strip())
    return int(m.group(1)) if m else None


class ShapIForestExplainer:
    """Wraps `shap.TreeExplainer` for an `IsolationForest` and maps top features to `Attribution`s."""

    def __init__(
        self,
        model: Any,
        feature_names: list[str],
        *,
        feature_baselines: dict[str, float] | None = None,
        template_lookup: dict[int, str] | None = None,
        top_k: int = 5,
    ) -> None:
        self.model = model
        self.feature_names = list(feature_names)
        self.feature_baselines = dict(feature_baselines or {})
        self.template_lookup = dict(template_lookup or {})
        self.top_k = top_k
        self._explainer = shap.TreeExplainer(model)

    def shap_values_for_anomaly(self, x: np.ndarray) -> np.ndarray:
        """Return SHAP values oriented so positive values push a sample toward being anomalous.

        In scikit-learn's IsolationForest, `TreeExplainer` explains the internal tree path-length
        output where *smaller/negative* values correspond to anomalies. Negating aligns SHAP sign
        with our anomaly score (`-decision_function(X)`).
        """
        arr = np.asarray(x, dtype=np.float64)
        single = arr.ndim == 1
        if single:
            arr = arr.reshape(1, -1)

        raw = self._explainer.shap_values(arr)
        if isinstance(raw, list):
            raw = raw[0]
        values = -np.asarray(raw, dtype=np.float64)
        return values[0] if single else values

    def explain_row(
        self,
        row_values: np.ndarray,
        *,
        shap_row: np.ndarray | None = None,
        top_k: int | None = None,
    ) -> list[Attribution]:
        """Produce top-K `Attribution` objects for one feature vector."""
        k = top_k if top_k is not None else self.top_k
        vals = np.asarray(row_values, dtype=np.float64).ravel()
        if shap_row is None:
            shap_row = self.shap_values_for_anomaly(vals)
        else:
            shap_row = np.asarray(shap_row, dtype=np.float64).ravel()

        # Prioritize features pushing toward anomaly (positive shap), falling back to |shap|
        order = np.argsort(-np.where(shap_row > 0, shap_row, -1e9 + shap_row))
        chosen = order[: min(k, len(self.feature_names))]

        attributions: list[Attribution] = []
        for idx in chosen:
            fname = self.feature_names[int(idx)]
            tpl_id = parse_template_id_from_feature(fname)
            tpl_text = self.template_lookup.get(tpl_id) if tpl_id is not None else None
            canonical_feature = f"tpl:E{tpl_id}" if tpl_id is not None else fname
            desc = f"Template E{tpl_id}: {tpl_text}" if tpl_text else None
            attributions.append(
                Attribution(
                    feature=canonical_feature,
                    value=round(float(vals[int(idx)]), 6),
                    baseline=(
                        round(float(self.feature_baselines[fname]), 6)
                        if fname in self.feature_baselines
                        else None
                    ),
                    shap=round(float(shap_row[int(idx)]), 6),
                    template_id=tpl_id,
                    description=desc,
                )
            )
        return attributions

    def explain_batch(
        self,
        matrix: np.ndarray,
        *,
        top_k: int | None = None,
    ) -> list[list[Attribution]]:
        """Compute SHAP explanations for a batch of anomalous rows in a single TreeExplainer pass."""
        arr = np.asarray(matrix, dtype=np.float64)
        if arr.size == 0:
            return []
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        shap_matrix = self.shap_values_for_anomaly(arr)
        return [
            self.explain_row(arr[i], shap_row=shap_matrix[i], top_k=top_k)
            for i in range(arr.shape[0])
        ]
