"""Pipeline de download, carregamento, pré-processamento específico, inferência e Grad-CAM."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

# Silencia avisos inofensivos de CUDA/alocador em máquinas apenas CPU
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("ABSL_MIN_LOG_LEVEL", "3")

import numpy as np
import requests
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications.densenet import preprocess_input as prep_dense
from tensorflow.keras.applications.efficientnet import preprocess_input as prep_eff
from tensorflow.keras.applications.mobilenet_v3 import preprocess_input as prep_mobile
from tensorflow.keras.applications.resnet50 import preprocess_input as prep_resnet
from tensorflow.keras.applications.vgg16 import preprocess_input as prep_vgg

from src.config import (
    CLASS_NAMES,
    IMG_SIZE,
    MODEL_SPECS,
    MODELS_DIR,
    RELEASE_BASE_URL,
    RELEASE_PAGE_URL,
    RELEASE_TAG,
)

PREPROCESS_MAP: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "VGG16": prep_vgg,
    "ResNet50": prep_resnet,
    "DenseNet121": prep_dense,
    "MobileNetV3Large": prep_mobile,
    "EfficientNetB0": prep_eff,
}


def get_model_path(model_name: str) -> Path:
    filename = str(MODEL_SPECS[model_name]["filename"])
    return MODELS_DIR / filename


def is_model_available_locally(model_name: str) -> bool:
    path = get_model_path(model_name)
    return path.exists() and path.stat().st_size > 1_000_000


def ensure_model_file(
    model_name: str,
    progress_callback: Callable[[float, float, float], None] | None = None,
) -> Path:
    """Garante que o arquivo .keras existe em models/, baixando da GitHub Release se necessário."""
    path = get_model_path(model_name)
    if path.exists() and path.stat().st_size > 1_000_000:
        return path

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    filename = path.name
    url = f"{RELEASE_BASE_URL}/{filename}"
    part_path = path.with_name(f"{filename}.part")

    try:
        with requests.get(url, stream=True, timeout=(15, 120)) as resp:
            if resp.status_code == 404:
                raise RuntimeError(
                    f"Pesos de '{model_name}' ({filename}) não encontrados na Release "
                    f"'{RELEASE_TAG}'. Publique os arquivos otimizados em {RELEASE_PAGE_URL} "
                    f"ou coloque '{filename}' manualmente em 'models/'."
                )
            resp.raise_for_status()

            total_bytes = int(resp.headers.get("content-length", 0))
            downloaded = 0
            with open(part_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 256):
                    if not chunk:
                        continue
                    f.write(chunk)
                    downloaded += len(chunk)
                    if progress_callback and total_bytes > 0:
                        progress_callback(
                            min(downloaded / total_bytes, 1.0),
                            downloaded / (1024 * 1024),
                            total_bytes / (1024 * 1024),
                        )

        if part_path.stat().st_size < 1_000_000:
            raise RuntimeError(
                f"Download incompleto ou inválido para '{filename}' ({part_path.stat().st_size} bytes)."
            )
        os.replace(part_path, path)
        return path
    except Exception:
        if part_path.exists():
            part_path.unlink()
        raise


def load_single_model(model_name: str) -> tf.keras.Model:
    """Carrega um único modelo em modo somente inferência (sem estado do otimizador)."""
    path = ensure_model_file(model_name)
    return tf.keras.models.load_model(path, compile=False)


def prepare_image_array(image: Image.Image) -> tuple[Image.Image, np.ndarray]:
    """Converte a imagem para RGB, redimensiona para 224x224 e retorna (PIL, float32 batch)."""
    rgb = image.convert("RGB") if image.mode != "RGB" else image.copy()
    resized = rgb.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)
    return resized, np.expand_dims(arr, axis=0)


def preprocess_for_model(batch_rgb_float32: np.ndarray, model_name: str) -> np.ndarray:
    """Aplica o preprocess_input exato utilizado no treinamento da arquitetura."""
    prep_fn = PREPROCESS_MAP[model_name]
    return np.asarray(prep_fn(batch_rgb_float32.copy()), dtype=np.float32)


def predict_with_model(
    model: tf.keras.Model,
    model_name: str,
    batch_rgb_float32: np.ndarray,
) -> dict[str, Any]:
    """Executa inferência para uma arquitetura medindo a latência real."""
    x = preprocess_for_model(batch_rgb_float32, model_name)
    tensor_in = tf.convert_to_tensor(x, dtype=tf.float32)

    t0 = time.perf_counter()
    probs = model(tensor_in, training=False).numpy()[0]
    latency_ms = (time.perf_counter() - t0) * 1000.0

    pred_idx = int(np.argmax(probs))
    return {
        "model_name": model_name,
        "probabilities": probs,
        "pred_index": pred_idx,
        "pred_class": CLASS_NAMES[pred_idx],
        "confidence": float(probs[pred_idx]) * 100.0,
        "latency_ms": float(latency_ms),
    }


def _turbo_colormap(values: np.ndarray) -> np.ndarray:
    """Mapeia valores normalizados [0, 1] para RGB via aproximação polinomial suave (Turbo)."""
    v = np.clip(values, 0.0, 1.0)
    r = np.clip(
        0.13572138 + v * (4.61539260 + v * (-42.66032258 + v * (132.13108234 + v * (-152.94239396 + v * 59.28637943)))),
        0.0,
        1.0,
    )
    g = np.clip(
        0.09140261 + v * (2.19418839 + v * (4.84296658 + v * (-14.18503333 + v * (4.27729857 + v * 2.82956604)))),
        0.0,
        1.0,
    )
    b = np.clip(
        0.10667330 + v * (12.64194608 + v * (-60.58204836 + v * (110.36276771 + v * (-89.90310912 + v * 27.34824973)))),
        0.0,
        1.0,
    )
    return np.stack([r, g, b], axis=-1)


def _resolve_gradcam_layer(model: tf.keras.Model, model_name: str) -> tf.keras.layers.Layer:
    """Retorna a última camada espacial 4D para Grad-CAM."""
    preferred = str(MODEL_SPECS[model_name]["gradcam_layer"])
    try:
        layer = model.get_layer(preferred)
        if len(layer.output.shape) == 4:
            return layer
    except ValueError:
        pass

    # Fallback: última camada espacial antes da agregação global (GAP)
    for idx, layer in enumerate(model.layers):
        if isinstance(layer, tf.keras.layers.GlobalAveragePooling2D) and idx > 0:
            prev = model.layers[idx - 1]
            if len(prev.output.shape) == 4:
                return prev

    for layer in reversed(model.layers):
        if len(layer.output.shape) == 4:
            return layer

    raise ValueError(f"Nenhuma camada convolucional 4D encontrada para Grad-CAM em {model_name}.")


# Cache do grafo Grad-CAM por modelo para evitar recriação de grafos e vazamento de RAM
_GRAD_MODEL_CACHE: dict[tuple[int, str], tuple[tf.keras.Model, bool, tf.keras.layers.Layer]] = {}


def _get_grad_model(
    model: tf.keras.Model,
    model_name: str,
) -> tuple[tf.keras.Model, bool, tf.keras.layers.Layer]:
    cache_key = (id(model), model_name)
    cached = _GRAD_MODEL_CACHE.get(cache_key)
    if cached is not None:
        return cached

    target_layer = _resolve_gradcam_layer(model, model_name)
    last_layer = model.layers[-1]
    use_logits = (
        isinstance(last_layer, tf.keras.layers.Dense)
        and hasattr(last_layer, "kernel")
        and getattr(last_layer, "bias", None) is not None
    )

    if use_logits:
        grad_model = tf.keras.Model(
            inputs=model.inputs,
            outputs=[target_layer.output, last_layer.input],
        )
    else:
        grad_model = tf.keras.Model(
            inputs=model.inputs,
            outputs=[target_layer.output, model.output],
        )

    entry = (grad_model, use_logits, last_layer)
    _GRAD_MODEL_CACHE[cache_key] = entry
    return entry


def compute_gradcam_heatmap(
    model: tf.keras.Model,
    model_name: str,
    batch_rgb_float32: np.ndarray,
    pred_index: int,
    target_size: tuple[int, int] = (IMG_SIZE, IMG_SIZE),
) -> np.ndarray:
    """Calcula o mapa de calor Grad-CAM normalizado [0, 1] (sem sobrepor à imagem).

    Usa o logit pré-Softmax da última camada Dense (Selvaraju et al., 2017) para
    evitar saturação do gradiente quando a confiança atinge ~100%.
    """
    grad_model, use_logits, last_layer = _get_grad_model(model, model_name)

    x = tf.convert_to_tensor(preprocess_for_model(batch_rgb_float32, model_name), dtype=tf.float32)

    with tf.GradientTape() as tape:
        conv_outputs, head_out = grad_model(x, training=False)
        if use_logits:
            logits = tf.matmul(head_out, last_layer.kernel) + last_layer.bias
            class_channel = logits[:, pred_index]
        else:
            class_channel = head_out[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    if grads is None:
        raise RuntimeError(f"Gradiente nulo ao calcular Grad-CAM para {model_name}.")

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_map = conv_outputs[0]
    heatmap = conv_map @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0.0)
    max_val = float(tf.reduce_max(heatmap).numpy())
    if max_val > 1e-12:
        heatmap = heatmap / max_val
    heatmap_np = heatmap.numpy().astype(np.float32)

    # Redimensionamento bicúbico suave para o tamanho final
    hm_img = Image.fromarray(np.uint8(np.clip(heatmap_np * 255.0, 0, 255)), mode="L")
    hm_resized = hm_img.resize(target_size, Image.Resampling.BICUBIC)
    return np.asarray(hm_resized, dtype=np.float32) / 255.0


def apply_gradcam_overlay(
    resized_pil: Image.Image,
    heatmap_norm: np.ndarray,
    alpha: float = 0.55,
) -> Image.Image:
    """Sobrepõe um mapa de calor Grad-CAM já calculado sobre a imagem (operação instantânea)."""
    cmap_rgb = _turbo_colormap(heatmap_norm)
    base_rgb = np.asarray(resized_pil.convert("RGB"), dtype=np.float32) / 255.0
    blend_weight = np.clip(heatmap_norm[..., None] * 1.25, 0.0, 1.0) * float(alpha)
    overlay = (1.0 - blend_weight) * base_rgb + blend_weight * cmap_rgb
    return Image.fromarray(np.uint8(np.clip(overlay * 255.0, 0, 255)))


def compute_gradcam_overlay(
    model: tf.keras.Model,
    model_name: str,
    resized_pil: Image.Image,
    batch_rgb_float32: np.ndarray,
    pred_index: int,
    alpha: float = 0.55,
) -> Image.Image:
    """Wrapper de conveniência que calcula e sobrepõe o mapa Grad-CAM em uma chamada."""
    hm_norm = compute_gradcam_heatmap(
        model,
        model_name,
        batch_rgb_float32,
        pred_index,
        target_size=resized_pil.size,
    )
    return apply_gradcam_overlay(resized_pil, hm_norm, alpha=alpha)
