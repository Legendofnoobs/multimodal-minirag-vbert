"""Train balanced Logistic Regression visual-intent gate with honest CV metrics.

Reports:
- Macro F1, Balanced Accuracy, Precision/Recall per class, and Confusion Matrix
- Saves both the fitted gate (artifacts/logreg_gate.pkl) AND out-of-fold visual
  probabilities (artifacts/logreg_oof_probs.json) so evaluate.py runs with ZERO leakage.
"""

from __future__ import annotations

import json
import pickle

import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

import config
from src.adaptive_gate import LogRegAdaptiveGate
from src.lmstudio_client import LMStudioClient


def main() -> None:
    if not config.EVAL_QUERIES_PATH.exists():
        raise FileNotFoundError(f"Missing {config.EVAL_QUERIES_PATH}. Run scripts/setup_data.py first.")

    queries = json.loads(config.EVAL_QUERIES_PATH.read_text(encoding="utf-8"))
    texts = [q["query"] for q in queries]
    qids = [q["id"] for q in queries]
    # Label 1 = visual branch helpful (table_chart or multi_hop), 0 = text_only
    labels = np.array([0 if q.get("category") == "text_only" else 1 for q in queries], dtype=np.int64)

    class_counts = np.bincount(labels, minlength=2)
    print(f"Class distribution: text_only(0)={class_counts[0]}, visual/numeric(1)={class_counts[1]}")

    client = LMStudioClient()
    if not client.is_available():
        print("LM Studio is not running at http://localhost:1234/v1. Start it with an embedding model.")
        raise SystemExit(1)

    client.auto_configure(save_to_env=False)
    embs = client.embed(texts)
    embs = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-8)

    n_splits = max(2, min(5, int(class_counts.min())))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    gate = LogRegAdaptiveGate(skip_prob_visual_ceiling=0.35, C=1.0)
    oof_probs = cross_val_predict(gate.clf, embs, labels, cv=skf, method="predict_proba")[:, 1]
    oof_preds = (oof_probs >= gate.skip_prob_visual_ceiling).astype(np.int64)

    bal_acc = balanced_accuracy_score(labels, oof_preds)
    macro_f1 = f1_score(labels, oof_preds, average="macro")
    cm = confusion_matrix(labels, oof_preds)

    print(f"\n=== Balanced LogReg Gate ({n_splits}-fold Out-of-Fold CV, threshold={gate.skip_prob_visual_ceiling}) ===")
    print(f"Balanced Accuracy : {bal_acc:.4f}")
    print(f"Macro F1          : {macro_f1:.4f}")
    print(f"Confusion Matrix  :\n{cm}")
    print("\nPer-class report:")
    print(classification_report(labels, oof_preds, target_names=["text_only(0)", "visual_numeric(1)"], digits=4))

    # Save out-of-fold probabilities for leakage-free evaluation
    oof_map = {qid: round(float(p), 5) for qid, p in zip(qids, oof_probs)}
    oof_path = config.ARTIFACTS_DIR / "logreg_oof_probs.json"
    oof_path.write_text(json.dumps(oof_map, indent=2), encoding="utf-8")

    # Fit final gate on full data for live interactive playground queries
    gate.fit(embs, labels)
    out_path = config.ARTIFACTS_DIR / "logreg_gate.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(gate, f)
    print(f"Saved OOF probabilities to {oof_path}")
    print(f"Saved trained gate to {out_path}")


if __name__ == "__main__":
    main()
