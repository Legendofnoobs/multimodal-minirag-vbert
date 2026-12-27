"""Option 1: Adaptive Query-Aware Gating (calibrated margin gate + balanced LogReg gate).

Key fix from diagnostic audit:
- Expanded visual/numerical/financial intent cues so table/chart/multi-hop queries
  are NOT mistakenly skipped by the zero-training gate.
- Dynamic alpha(q) gives majority weight to ModernVBERT on visual/numerical queries
  (down to alpha_min=0.18) and higher weight to MiniRAG on pure text queries
  (up to alpha_max=0.80).
- LogRegAdaptiveGate uses class_weight="balanced" to avoid collapsing to the majority class.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression

import config

VISUAL_INTENT_PATTERNS = [
    # Explicit visual / layout cues
    r"\b(chart|graph|plot|bar|line|pie|diagram|figure|fig\.?|image|photo|picture|map|logo|icon|color|colour)\b",
    r"\b(table|row|column|cell|header|grid|layout|screenshot|scan|form|signature|stamp|invoice|receipt)\b",
    r"\b(top|bottom|left|right|corner|beside|above|below|axis|legend|arrow|box|circle|highlighted|shown|displayed)\b",
    # Numerical, tabular, financial & comparison cues (where visual layout matters)
    r"\b(total|sum|percentage|percent|%|ratio|proportion|average|mean|median|change|difference|variance|delta)\b",
    r"\b(higher|lower|highest|lowest|largest|smallest|increase|decrease|growth|decline|exceed|exceeded|most|least)\b",
    r"\b(between\s+\d+|from\s+\d{4}|in\s+\d{4}|which\s+year|how\s+many|how\s+much|compare|comparison)\b",
    r"\b(assets?|liabilities?|equity|revenue|income|expense|profit|loss|margin|cash|debt|budget|balance|cost|price|amount|value|sales|tax|earnings|million|billion|thousand)\b",
]
_VISUAL_RE = re.compile("|".join(VISUAL_INTENT_PATTERNS), re.IGNORECASE)


def visual_intent_score(query: str) -> float:
    """Return heuristic visual/numerical intent score in [0, 1] from query keywords."""
    matches = _VISUAL_RE.findall(query or "")
    if not matches:
        return 0.0
    return min(1.0, len(matches) / 2.0)


def minmax_normalize(scores: Dict[str, float]) -> Dict[str, float]:
    """Min-max normalize a score dict into [0, 1]."""
    if not scores:
        return {}
    vals = list(scores.values())
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-9:
        return {k: 0.5 for k in scores}
    return {k: (v - lo) / (hi - lo) for k, v in scores.items()}


@dataclass
class GateDecision:
    skip_visual: bool
    alpha: float          # Weight on MiniRAG score; (1 - alpha) on ModernVBERT
    margin: float         # s1 - s2 normalized confidence margin
    visual_intent: float  # Heuristic visual/numerical intent (or LogReg prob) in [0, 1]
    reason: str


class MarginAdaptiveGate:
    """Zero-training score-margin + expanded visual/numerical-intent gate."""

    def __init__(
        self,
        margin_threshold: float = config.GATE_MARGIN_THRESHOLD,
        alpha_min: float = config.GATE_ALPHA_MIN,
        alpha_max: float = config.GATE_ALPHA_MAX,
        visual_skip_ceiling: float = 0.0,
    ) -> None:
        self.margin_threshold = margin_threshold
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.visual_skip_ceiling = visual_skip_ceiling

    def decide(self, query: str, text_scores: Dict[str, float]) -> GateDecision:
        norm_scores = minmax_normalize(text_scores)
        ordered = sorted(norm_scores.values(), reverse=True)
        if len(ordered) >= 2:
            margin = float(ordered[0] - ordered[1])
        elif len(ordered) == 1:
            margin = float(ordered[0])
        else:
            margin = 0.0

        v_intent = visual_intent_score(query)

        # Early-exit ONLY when query has NO visual/numerical cues AND text retriever is confident
        if margin >= self.margin_threshold and v_intent <= self.visual_skip_ceiling:
            return GateDecision(
                skip_visual=True,
                alpha=1.0,
                margin=round(margin, 4),
                visual_intent=round(v_intent, 4),
                reason="high_text_margin_no_visual_intent",
            )

        # Dynamic fusion weight alpha(q) in [alpha_min, alpha_max]:
        # High visual/numerical intent pushes alpha DOWN toward alpha_min (trust ModernVBERT more).
        # Pure text queries with high margin push alpha UP toward alpha_max (trust MiniRAG more).
        margin_term = min(margin / max(self.margin_threshold, 1e-6), 1.0)
        text_lean = 0.35 * margin_term + 0.65 * (1.0 - v_intent)
        alpha = float(np.clip(self.alpha_min + (self.alpha_max - self.alpha_min) * text_lean, self.alpha_min, self.alpha_max))
        return GateDecision(
            skip_visual=False,
            alpha=round(alpha, 4),
            margin=round(margin, 4),
            visual_intent=round(v_intent, 4),
            reason="run_visual_fusion",
        )


def fuse_scores(
    text_scores: Dict[str, float],
    visual_scores: Dict[str, float],
    alpha: float,
) -> Dict[str, float]:
    """Blend min-max normalized MiniRAG and ModernVBERT scores: alpha*S_text + (1-alpha)*S_vis."""
    nt = minmax_normalize(text_scores)
    nv = minmax_normalize(visual_scores)
    all_ids = set(nt.keys()) | set(nv.keys())
    return {
        pid: alpha * nt.get(pid, 0.0) + (1.0 - alpha) * nv.get(pid, 0.0)
        for pid in all_ids
    }


class LogRegAdaptiveGate:
    """Balanced Logistic Regression gate on query embeddings (ablation vs margin gate)."""

    def __init__(self, skip_prob_visual_ceiling: float = 0.35, C: float = 1.0) -> None:
        self.skip_prob_visual_ceiling = skip_prob_visual_ceiling
        # scikit-learn 1.10+ deprecates C in favor of alpha = 1 / C
        self.clf = LogisticRegression(class_weight="balanced", alpha=1.0 / max(C, 1e-9), max_iter=1000)
        self._fitted = False

    def fit(self, query_embeddings: np.ndarray, needs_visual: Sequence[int]) -> None:
        """Train gate where label 1 = needs visual retriever, 0 = text_only sufficient."""
        y = np.asarray(needs_visual, dtype=np.int64)
        self.clf.fit(query_embeddings, y)
        self._fitted = True

    def predict_visual_prob(self, query_embedding: np.ndarray) -> float:
        if not self._fitted:
            raise RuntimeError("LogRegAdaptiveGate must be fitted before prediction.")
        return float(self.clf.predict_proba(query_embedding.reshape(1, -1))[0, 1])

    def decide(self, query_embedding: np.ndarray) -> GateDecision:
        prob_visual = self.predict_visual_prob(query_embedding)
        skip_visual = prob_visual < self.skip_prob_visual_ceiling
        if skip_visual:
            alpha = 1.0
        else:
            alpha = float(
                np.clip(
                    config.GATE_ALPHA_MAX - (config.GATE_ALPHA_MAX - config.GATE_ALPHA_MIN) * prob_visual,
                    config.GATE_ALPHA_MIN,
                    config.GATE_ALPHA_MAX,
                )
            )
        return GateDecision(
            skip_visual=skip_visual,
            alpha=round(alpha, 4),
            margin=0.0,
            visual_intent=round(prob_visual, 4),
            reason="logreg_balanced_gate",
        )
