"""Task 3.1: export the dialect-vs-MSA model to a Hugging Face folder (no pickle) and check it.

  .venv-2/bin/python najdi-classifier/export_hf.py            # -> outputs/najdi-classifier/hf/

Writes model.safetensors (scaler mean/scale, logistic-regression weights), config.json, inference.py
(numpy + transformers only) and README.md (model card), then checks that the exported weights give the
same probabilities as model.joblib on the cached SADA features. Upload is a separate, explicit step.
"""

import json
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
from safetensors.numpy import save_file

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = ROOT / "outputs" / "najdi-classifier"
OUT = SRC / "hf"


def main():
    bundle = joblib.load(SRC / "model.joblib")
    scaler, clf = bundle["model"].named_steps["standardscaler"], bundle["model"].named_steps["logisticregression"]
    classes = list(clf.classes_)
    # binary logistic regression: coef_ scores classes_[1]; store weights for "Dialect" directly
    sign = 1.0 if classes[1] == "Dialect" else -1.0
    tensors = {
        "scaler_mean": scaler.mean_.astype(np.float32),
        "scaler_scale": scaler.scale_.astype(np.float32),
        "weight": (sign * clf.coef_[0]).astype(np.float32),
        "bias": np.array([sign * clf.intercept_[0]], np.float32),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    save_file(tensors, OUT / "model.safetensors")
    meta = json.loads((SRC / "model.json").read_text())
    config = {
        "encoder": bundle["encoder"],
        "layers": bundle["layers"],
        "pooling": "mean over real audio frames (50/s)",
        "sample_rate": 16000,
        "max_seconds": 30,
        "positive_class": "Dialect",
        "negative_class": "MSA",
        "model": meta["model_name"],
        "cv_auc": meta["cv_auc"],
        "test_auc": meta["test_auc"],
        "test_balanced_accuracy": meta["test_bal_acc"],
        "training_clips_sha256": meta["clips_sha256"],
    }
    (OUT / "config.json").write_text(json.dumps(config, indent=2))
    shutil.copy(HERE / "hf_inference.py", OUT / "inference.py")
    shutil.copy(HERE / "hf_model_card.md", OUT / "README.md")

    # same probabilities as the sklearn model?
    sys.path.insert(0, str(OUT))
    from inference import probability  # noqa: E402

    z = np.load(SRC / "features.npz")
    x = np.concatenate([z[f"l{l}"] for l in bundle["layers"]], 1)[:500]
    ref = bundle["model"].predict_proba(x)[:, classes.index("Dialect")]
    got = probability(x, {k: v for k, v in tensors.items()})
    diff = float(np.abs(ref - got).max())
    print(f"max |p_sklearn - p_export| on 500 clips: {diff:.2e}")
    assert diff < 1e-4, "exported weights do not reproduce the model"
    print(f"wrote {OUT}: {sorted(p.name for p in OUT.iterdir())}")


if __name__ == "__main__":
    main()
