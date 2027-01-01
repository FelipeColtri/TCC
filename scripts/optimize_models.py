"""Otimiza os modelos .keras removendo o estado do otimizador Adam para inferência.

Mantém os pesos em float32 idênticos (validação automática de diferença máxima < 1e-6)
e reduz o tamanho total dos 5 arquivos de ~588 MB para ~215 MB.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import tensorflow as tf

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_FILES = [
    "MobileNetV3Large_best.keras",
    "EfficientNetB0_best.keras",
    "DenseNet121_best.keras",
    "VGG16_best.keras",
    "ResNet50_best.keras",
]


def optimize_model(model_path: Path, dummy_input: np.ndarray) -> tuple[float, float, int, float]:
    orig_mb = model_path.stat().st_size / (1024 * 1024)
    model = tf.keras.models.load_model(model_path, compile=False)
    params = model.count_params()
    pred_before = model(dummy_input, training=False).numpy()

    tmp_path = model_path.with_name(f"{model_path.stem}.opt.keras")
    try:
        model.save(tmp_path)
        tf.keras.backend.clear_session()

        reloaded = tf.keras.models.load_model(tmp_path, compile=False)
        pred_after = reloaded(dummy_input, training=False).numpy()
        max_diff = float(np.max(np.abs(pred_before - pred_after)))
        if max_diff >= 1e-6:
            raise AssertionError(
                f"Diferença numérica acima do limite em {model_path.name}: {max_diff:.2e}"
            )

        opt_mb = tmp_path.stat().st_size / (1024 * 1024)
        os.replace(tmp_path, model_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    finally:
        tf.keras.backend.clear_session()

    return orig_mb, opt_mb, params, max_diff


def main() -> None:
    rng = np.random.default_rng(42)
    dummy_input = rng.uniform(0.0, 255.0, size=(1, 224, 224, 3)).astype(np.float32)

    total_orig = 0.0
    total_opt = 0.0

    print(f"{'Modelo':<30} {'Antes':>9} {'Depois':>9} {'Redução':>8} {'Params':>12} {'Max Diff':>10}")
    print("-" * 86)

    for filename in MODEL_FILES:
        path = MODELS_DIR / filename
        if not path.exists():
            print(f"[AVISO] Não encontrado: {path}")
            continue
        orig_mb, opt_mb, params, max_diff = optimize_model(path, dummy_input)
        reduction = (1.0 - opt_mb / orig_mb) * 100.0 if orig_mb > 0 else 0.0
        total_orig += orig_mb
        total_opt += opt_mb
        print(
            f"{filename:<30} {orig_mb:>7.2f}MB {opt_mb:>7.2f}MB {reduction:>7.1f}% "
            f"{params:>12,} {max_diff:>10.2e}"
        )

    total_reduction = (1.0 - total_opt / total_orig) * 100.0 if total_orig > 0 else 0.0
    print("-" * 86)
    print(f"{'TOTAL':<30} {total_orig:>7.2f}MB {total_opt:>7.2f}MB {total_reduction:>7.1f}%")


if __name__ == "__main__":
    main()
