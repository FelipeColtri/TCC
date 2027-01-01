"""Aplicação Streamlit — Diagnóstico Foliar de Macieiras com CNNs e Grad-CAM (XAI)."""

from __future__ import annotations

import gc
import hashlib
import io
import os
from collections import Counter

# Silencia avisos inofensivos de CUDA/alocador em máquinas sem GPU NVIDIA ativa
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("ABSL_MIN_LOG_LEVEL", "3")

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.config import (
    CLASS_INFO,
    CLASS_NAMES,
    DATASET_DISTRIBUTION,
    FIGURES_DIR,
    GITHUB_URL,
    MODEL_SPECS,
    MONOGRAFIA_URL,
    RELEASE_TAG,
    SAMPLE_IMAGES,
    TCC_F1_BY_CLASS,
)
from src.cropper_component import default_centered_square, render_interactive_cropper
from src.image_input_component import render_unified_image_input
from src.inference import (
    apply_gradcam_overlay,
    compute_gradcam_heatmap,
    ensure_model_file,
    is_model_available_locally,
    load_single_model,
    predict_with_model,
    prepare_image_array,
)

# ---------------------------------------------------------------------------
# Configuração da Página e Estilo Visual
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Diagnóstico Foliar de Macieiras | CNNs & Grad-CAM",
    page_icon="🍎",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.3rem;
        padding-bottom: 2.2rem;
        max-width: 1320px;
    }

    /* Banner Hero */
    .hero-card {
        background: linear-gradient(135deg, #0F3D2B 0%, #1B6B4A 58%, #25855C 100%);
        color: #FFFFFF;
        padding: 1.4rem 1.75rem;
        border-radius: 16px;
        margin-bottom: 1.1rem;
        box-shadow: 0 8px 24px rgba(15, 61, 43, 0.14);
    }
    .hero-kicker {
        font-size: 0.77rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #B7E4C7;
        margin-bottom: 0.3rem;
    }
    .hero-title {
        font-size: 1.68rem;
        font-weight: 700;
        line-height: 1.2;
        margin: 0 0 0.38rem 0;
        color: #FFFFFF;
    }
    .hero-subtitle {
        font-size: 0.94rem;
        color: #E6F4EC;
        margin: 0 0 0.9rem 0;
        max-width: 820px;
    }
    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
    }
    .hero-pill {
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.24);
        color: #FFFFFF;
        padding: 0.22rem 0.68rem;
        border-radius: 999px;
        font-size: 0.77rem;
        font-weight: 600;
    }

    /* Cards de KPI */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.75rem;
        margin-bottom: 0.9rem;
    }
    .kpi-grid-2x2 {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.7rem;
        margin-bottom: 0.85rem;
    }
    @media (max-width: 900px) {
        .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    .kpi-card {
        background: #F6FAF7;
        border: 1px solid #DCE8DF;
        border-radius: 12px;
        padding: 0.82rem 0.95rem;
    }
    .kpi-label {
        font-size: 0.73rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #4A6355;
        margin-bottom: 0.2rem;
    }
    .kpi-value {
        font-size: 1.35rem;
        font-weight: 700;
        color: #123325;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.75rem;
        color: #5C7266;
        margin-top: 0.15rem;
    }

    /* Card de Diagnóstico e Ficha Agronômica */
    .diag-card {
        background: #FFFFFF;
        border: 1px solid #DCE8DF;
        border-left: 6px solid var(--accent-color, #1B6B4A);
        border-radius: 12px;
        padding: 1.1rem 1.25rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 2px 10px rgba(18, 51, 37, 0.05);
    }
    .class-badge {
        display: inline-block;
        font-size: 0.73rem;
        font-weight: 700;
        padding: 0.18rem 0.62rem;
        border-radius: 999px;
        letter-spacing: 0.03em;
        text-transform: uppercase;
        margin-bottom: 0.42rem;
    }
    .diag-title {
        font-size: 1.36rem;
        font-weight: 700;
        color: #16241C;
        margin: 0 0 0.2rem 0;
    }
    .diag-meta {
        font-size: 0.85rem;
        color: #4D6256;
        margin: 0 0 0.55rem 0;
    }
    .diag-desc {
        font-size: 0.90rem;
        color: #24362C;
        line-height: 1.5;
        margin: 0;
    }

    /* Cards de Pipeline (Metodologia) */
    .step-card {
        background: #F6FAF7;
        border: 1px solid #DCE8DF;
        border-radius: 12px;
        padding: 0.95rem 1.05rem;
        height: 100%;
    }
    .step-num {
        font-size: 0.73rem;
        font-weight: 700;
        color: #1B6B4A;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    .step-title {
        font-size: 1.02rem;
        font-weight: 700;
        color: #123325;
        margin: 0.15rem 0 0.3rem 0;
    }
    .step-body {
        font-size: 0.86rem;
        color: #364B3F;
        line-height: 1.45;
    }

    /* Checkboxes mais compactas na sidebar */
    section[data-testid="stSidebar"] .stCheckbox {
        margin-bottom: -0.35rem;
    }

    button[data-baseweb="tab"] {
        font-weight: 600;
        font-size: 0.94rem;
        padding: 0.52rem 0.85rem;
    }

    .app-footer {
        margin-top: 2rem;
        padding-top: 0.9rem;
        border-top: 1px solid #E3ECE6;
        font-size: 0.82rem;
        color: #5C7266;
        text-align: center;
    }
    .sidebar-card {
        background: #FFFFFF;
        border: 1px solid #DCE8DF;
        border-radius: 10px;
        padding: 0.85rem 0.95rem;
        font-size: 0.84rem;
        color: #2B3E33;
        line-height: 1.48;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

_MAX_CACHE_ENTRIES = 10


# ---------------------------------------------------------------------------
# Estado e Cache de Modelos / Inferências / Grad-CAM
# ---------------------------------------------------------------------------
def _init_session_state() -> None:
    defaults: dict[str, object] = {
        "active_image_bytes": None,
        "active_source_label": "",
        "active_sample_name": None,
        "last_input_ts": None,
        "last_crop_action_ts": None,
        "committed_crop": None,
        "last_crop_norm": None,
        "analysis_ready": False,
        "pred_cache": {},
        "gradcam_cache": {},
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    # Todas as 5 arquiteturas marcadas por padrão
    for model_name in MODEL_SPECS:
        ck = f"chk_model_{model_name}"
        if ck not in st.session_state:
            st.session_state[ck] = True

    # Suporte a ?sample=Glomerella (carregado apenas na inicialização)
    if "query_sample_loaded" not in st.session_state:
        st.session_state["query_sample_loaded"] = True
        query_sample = st.query_params.get("sample", None)
        if query_sample in SAMPLE_IMAGES and SAMPLE_IMAGES[query_sample].exists():
            st.session_state["active_sample_name"] = query_sample
            st.session_state["active_image_bytes"] = SAMPLE_IMAGES[query_sample].read_bytes()
            st.session_state["active_source_label"] = f"Amostra de referência (TCC): {query_sample}"
            st.session_state["analysis_ready"] = True


def _trim_cache(cache_dict: dict) -> None:
    while len(cache_dict) > _MAX_CACHE_ENTRIES:
        oldest_key = next(iter(cache_dict))
        del cache_dict[oldest_key]


@st.cache_resource(show_spinner=False)
def get_cached_model(model_name: str):
    return load_single_model(model_name)


def ensure_and_load_models(selected_names: list[str]) -> dict[str, object]:
    """Garante presença local (baixando da GitHub Release se faltar) e carrega os modelos selecionados."""
    loaded: dict[str, object] = {}

    for name in selected_names:
        if not is_model_available_locally(name):
            progress_bar = st.progress(0.0, text=f"Baixando {name} da Release {RELEASE_TAG}...")

            def _on_progress(frac: float, dl_mb: float, total_mb: float) -> None:
                progress_bar.progress(
                    frac,
                    text=f"Baixando {name}: {dl_mb:.1f} / {total_mb:.1f} MB",
                )

            try:
                ensure_model_file(name, progress_callback=_on_progress)
            except Exception as exc:
                progress_bar.empty()
                st.error(str(exc))
                continue
            finally:
                progress_bar.empty()

    with st.spinner("Carregando arquiteturas selecionadas (apenas na primeira vez)..."):
        for name in selected_names:
            if not is_model_available_locally(name):
                continue
            try:
                loaded[name] = get_cached_model(name)
            except Exception as exc:
                st.error(f"Falha ao carregar {name}: {exc}")
    return loaded


def _compute_consensus(results: list[dict]) -> dict:
    """Combina as predições via média de probabilidades (Softmax Voting) e mede concordância."""
    avg_probs = sum(r["probabilities"] for r in results) / len(results)
    consensus_idx = int(avg_probs.argmax())
    consensus_class = CLASS_NAMES[consensus_idx]
    votes = Counter(r["pred_class"] for r in results)
    agreements = votes[consensus_class]
    avg_conf = float(avg_probs[consensus_idx]) * 100.0
    fastest = min(results, key=lambda r: r["latency_ms"])
    return {
        "class_name": consensus_class,
        "avg_probs": avg_probs,
        "confidence": avg_conf,
        "agreements": agreements,
        "total": len(results),
        "fastest_model": fastest["model_name"],
        "fastest_ms": fastest["latency_ms"],
    }


def _activate_sample(cls_name: str) -> None:
    """Callback disparado ao clicar em uma das 5 amostras de referência."""
    sample_path = SAMPLE_IMAGES[cls_name]
    if sample_path.exists():
        st.session_state["active_sample_name"] = cls_name
        st.session_state["active_image_bytes"] = sample_path.read_bytes()
        st.session_state["active_source_label"] = f"Amostra de referência (TCC): {cls_name}"
        st.session_state["committed_crop"] = None
        st.session_state["last_crop_norm"] = None
        st.session_state["analysis_ready"] = True
        st.query_params["sample"] = cls_name


def _render_hero() -> None:
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-kicker">Trabalho de Conclusão de Curso · Engenharia de Computação · UTFPR</div>
            <div class="hero-title">🍎 Diagnóstico Foliar de Macieiras com CNNs &amp; Grad-CAM</div>
            <div class="hero-subtitle">
                Classificação automatizada de doenças fúngicas, deficiências nutricionais e fitotoxicidade
                em folhas de macieira, comparando cinco arquiteturas convolucionais com explicabilidade Grad-CAM.
            </div>
            <div class="pill-row">
                <span class="hero-pill">5 Arquiteturas CNN</span>
                <span class="hero-pill">32.384 Patches (224×224)</span>
                <span class="hero-pill">93,36% Acurácia · MobileNetV3Large</span>
                <span class="hero-pill">5-Fold CV + Teste Cego 10%</span>
                <span class="hero-pill">XAI · Grad-CAM</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar() -> tuple[list[str], bool, float]:
    st.sidebar.markdown("### ⚙️ Arquiteturas Ativas")

    selected_models: list[str] = []
    for model_name, spec in MODEL_SPECS.items():
        acc_str = f"{spec['tcc_acc']:.1f}%".replace(".", ",")
        label = f"{model_name} · {acc_str}"
        if st.sidebar.checkbox(label, key=f"chk_model_{model_name}"):
            selected_models.append(model_name)

    st.sidebar.divider()
    st.sidebar.markdown("### 🔍 Explicabilidade (XAI)")
    enable_gradcam = st.sidebar.toggle("Gerar mapa de calor Grad-CAM", value=True)
    alpha = st.sidebar.slider(
        "Opacidade do mapa de calor",
        min_value=0.20,
        max_value=0.80,
        value=0.55,
        step=0.05,
        disabled=not enable_gradcam,
    )

    st.sidebar.divider()
    st.sidebar.markdown(
        f"""
        <div class="sidebar-card">
            <strong>Sobre o Estudo</strong><br>
            Autor: <b>Felipe José Aleixo Coltri</b><br>
            Orientação: Profª. Drª. Rúbia E. O. Schultz Ascari<br>
            Instituição: UTFPR — Campus Pato Branco<br><br>
            <a href="{GITHUB_URL}" target="_blank">🔗 Repositório no GitHub</a><br>
            <a href="{MONOGRAFIA_URL}" target="_blank">📄 Ler Monografia Completa (PDF)</a>
        </div>
        """,
        unsafe_allow_html=True,
    )
    return selected_models, enable_gradcam, alpha


# ---------------------------------------------------------------------------
# Aba 1 — Diagnóstico Interativo
# ---------------------------------------------------------------------------
def _crop_from_norm(image: Image.Image, box: list[float]) -> tuple[Image.Image, tuple[int, int, int, int]]:
    w, h = image.size
    x0 = max(0, min(w - 1, int(round(box[0] * w))))
    y0 = max(0, min(h - 1, int(round(box[1] * h))))
    x1 = max(x0 + 1, min(w, int(round(box[2] * w))))
    y1 = max(y0 + 1, min(h, int(round(box[3] * h))))
    return image.crop((x0, y0, x1, y1)), (x0, y0, x1, y1)


def _render_diagnosis_tab(selected_models: list[str], enable_gradcam: bool, alpha: float) -> None:
    st.markdown("#### 1. Escolha uma imagem para análise")

    picked = render_unified_image_input()
    if picked is not None and picked["ts"] != st.session_state["last_input_ts"]:
        st.session_state["last_input_ts"] = picked["ts"]
        st.session_state["active_image_bytes"] = picked["bytes"]
        st.session_state["active_sample_name"] = None
        if picked["source"] == "paste":
            st.session_state["active_source_label"] = "Imagem colada (Ctrl+V)"
        else:
            st.session_state["active_source_label"] = f"Upload: {picked['name']}"
        st.session_state["committed_crop"] = None
        if "sample" in st.query_params:
            del st.query_params["sample"]

        # Se for foto grande externa, abre direto o recortador sem executar antes da confirmação
        try:
            tmp_im = Image.open(io.BytesIO(picked["bytes"]))
            tw, th = tmp_im.size
            if max(tw, th) > 260:
                st.session_state["last_crop_norm"] = default_centered_square(tw, th)
                st.session_state["analysis_ready"] = False
            else:
                st.session_state["last_crop_norm"] = None
                st.session_state["analysis_ready"] = True
        except Exception:
            st.session_state["analysis_ready"] = False
        st.rerun()

    st.caption("Amostras de referência do TCC:")
    btn_cols = st.columns(len(CLASS_NAMES), gap="small")
    for col, cls_name in zip(btn_cols, CLASS_NAMES):
        is_active = st.session_state["active_sample_name"] == cls_name
        btn_type = "primary" if is_active else "secondary"
        col.button(
            cls_name,
            key=f"sample_btn_{cls_name}",
            type=btn_type,
            width="stretch",
            on_click=_activate_sample,
            args=(cls_name,),
        )

    img_bytes = st.session_state["active_image_bytes"]
    if not img_bytes:
        st.info("Envie ou cole uma imagem acima, ou selecione uma das amostras de referência.")
        gal_cols = st.columns(len(CLASS_NAMES))
        for col, cls_name in zip(gal_cols, CLASS_NAMES):
            p = SAMPLE_IMAGES[cls_name]
            if p.exists():
                col.image(str(p), caption=cls_name, width="stretch")
        return

    try:
        image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception as exc:
        st.error(f"Não foi possível abrir a imagem selecionada: {exc}")
        return

    source_label = str(st.session_state["active_source_label"])
    expected_class = st.session_state["active_sample_name"]
    orig_w, orig_h = image.size
    needs_cropper = expected_class is None and max(orig_w, orig_h) > 260

    # Recortador interativo diretamente sobre a imagem (executa SOMENTE ao clicar nos botões)
    if needs_cropper:
        cropper_key = f"cropper_{st.session_state['last_input_ts']}"
        action = render_interactive_cropper(
            image,
            initial_box=st.session_state["last_crop_norm"],
            key=cropper_key,
        )
        if action is not None and action["ts"] != st.session_state["last_crop_action_ts"]:
            st.session_state["last_crop_action_ts"] = action["ts"]
            if action["mode"] == "crop":
                st.session_state["committed_crop"] = action["box"]
                st.session_state["last_crop_norm"] = action["box"]
            else:
                st.session_state["committed_crop"] = None
            st.session_state["analysis_ready"] = True
            st.rerun()

        if not st.session_state["analysis_ready"]:
            st.caption("Selecione a região desejada acima e clique em Analisar recorte.")
            return

    # Determina a imagem final enviada às 5 CNNs
    crop_box = None
    if needs_cropper and st.session_state["committed_crop"] is not None:
        analysis_image, crop_box = _crop_from_norm(image, st.session_state["committed_crop"])
    else:
        analysis_image = image

    if not selected_models:
        st.warning("Selecione pelo menos uma arquitetura na barra lateral esquerda.")
        return

    loaded_models = ensure_and_load_models(selected_models)
    if not loaded_models:
        return

    resized_pil, batch_rgb = prepare_image_array(analysis_image)
    image_hash = hashlib.sha256(resized_pil.tobytes()).hexdigest()[:16]

    pred_cache: dict[tuple[str, str], dict] = st.session_state["pred_cache"]
    gradcam_cache: dict[tuple[str, str], object] = st.session_state["gradcam_cache"]

    missing_pred = [m for m in loaded_models if (image_hash, m) not in pred_cache]
    missing_cam = [
        m for m in loaded_models
        if enable_gradcam and (image_hash, m) not in gradcam_cache
    ]

    if missing_pred or missing_cam:
        with st.spinner("Executando inferência nas arquiteturas selecionadas..."):
            for model_name, model in loaded_models.items():
                key = (image_hash, model_name)
                if key not in pred_cache:
                    pred_cache[key] = predict_with_model(model, model_name, batch_rgb)
                if enable_gradcam and key not in gradcam_cache:
                    try:
                        gradcam_cache[key] = compute_gradcam_heatmap(
                            model,
                            model_name,
                            batch_rgb,
                            pred_cache[key]["pred_index"],
                            target_size=resized_pil.size,
                        )
                    except Exception as exc:
                        st.warning(f"Grad-CAM indisponível para {model_name}: {exc}")
        _trim_cache(pred_cache)
        _trim_cache(gradcam_cache)
        gc.collect()

    results = [pred_cache[(image_hash, m)] for m in loaded_models]
    raw_heatmaps = {
        m: gradcam_cache[(image_hash, m)]
        for m in loaded_models
        if enable_gradcam and (image_hash, m) in gradcam_cache
    }
    gradcams = {
        m: apply_gradcam_overlay(resized_pil, hm, alpha=alpha)
        for m, hm in raw_heatmaps.items()
    }

    consensus_gradcam = None
    if enable_gradcam and raw_heatmaps:
        if len(raw_heatmaps) == 1:
            consensus_gradcam = next(iter(gradcams.values()))
        else:
            mean_hm = np.mean(np.stack(list(raw_heatmaps.values()), axis=0), axis=0)
            hm_max = float(np.max(mean_hm))
            if hm_max > 1e-8:
                mean_hm = mean_hm / hm_max
            consensus_gradcam = apply_gradcam_overlay(resized_pil, mean_hm, alpha=alpha)

    consensus = _compute_consensus(results)
    info = CLASS_INFO[consensus["class_name"]]

    st.divider()
    st.markdown("#### 2. Resumo do Consenso")

    left_col, right_col = st.columns([1.05, 1.35], gap="large")

    with left_col:
        img_col1, img_col2 = st.columns(2, gap="small")
        with img_col1:
            cap_left = "Recorte analisado (224×224)" if crop_box else "Patch analisado (224×224)"
            st.image(resized_pil, caption=cap_left, width="stretch")
        with img_col2:
            if enable_gradcam and consensus_gradcam is not None:
                cap_right = (
                    f"Grad-CAM Médio ({len(raw_heatmaps)} CNNs)"
                    if len(raw_heatmaps) > 1
                    else f"Grad-CAM · {next(iter(raw_heatmaps.keys()))}"
                )
                st.image(consensus_gradcam, caption=cap_right, width="stretch")
            else:
                st.image(
                    analysis_image,
                    caption=f"Entrada ({analysis_image.size[0]}×{analysis_image.size[1]})",
                    width="stretch",
                )

        caption_parts = [f"{source_label}", f"{orig_w}×{orig_h} px"]
        if crop_box:
            cw = crop_box[2] - crop_box[0]
            ch = crop_box[3] - crop_box[1]
            caption_parts.append(f"Recorte: {cw}×{ch} px")
        if expected_class:
            match_txt = "acerto" if consensus["class_name"] == expected_class else "divergência"
            caption_parts.append(f"Real: {expected_class} ({match_txt})")
        st.caption(" · ".join(caption_parts))

        if enable_gradcam and consensus_gradcam is not None:
            st.caption("Grad-CAM: tons quentes indicam maior peso espacial na decisão.")

    with right_col:
        st.markdown(
            f"""
            <div class="kpi-grid-2x2">
                <div class="kpi-card">
                    <div class="kpi-label">Consenso (Ensemble)</div>
                    <div class="kpi-value">{consensus['class_name']}</div>
                    <div class="kpi-sub">Média Softmax ({consensus['total']} CNNs)</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Confiança Média</div>
                    <div class="kpi-value">{consensus['confidence']:.1f}%</div>
                    <div class="kpi-sub">Probabilidade média</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Concordância</div>
                    <div class="kpi-value">{consensus['agreements']}/{consensus['total']}</div>
                    <div class="kpi-sub">Arquiteturas alinhadas</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Menor Latência (CPU)</div>
                    <div class="kpi-value">{consensus['fastest_ms']:.0f} ms</div>
                    <div class="kpi-sub">{consensus['fastest_model']}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="diag-card" style="--accent-color: {info['color']};">
                <span class="class-badge" style="color: {info['color']}; background: {info['bg']};">
                    {info['category']}
                </span>
                <div class="diag-title">{info['full_name']}</div>
                <div class="diag-meta">
                    <strong>Agente / Causa:</strong> {info['agent']} ·
                    <strong>F1 no TCC (MobileNetV3Large):</strong> {info['f1_mobilenet']:.2f}%
                </div>
                <p class="diag-desc"><strong>Sintomas visuais:</strong> {info['symptoms']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if info["overlap_note"]:
            st.info(str(info["overlap_note"]), icon="ℹ️")

    # Seção 3 — Inspeção por Arquitetura (promovida e enriquecida)
    st.markdown("#### 3. Inspeção por Arquitetura")
    model_tabs = st.tabs([r["model_name"] for r in results])
    for tab, res in zip(model_tabs, results):
        m_name = res["model_name"]
        spec = MODEL_SPECS[m_name]
        probs = res["probabilities"]
        order_idx = np.argsort(probs)[::-1]
        top1_idx = int(order_idx[0])
        top2_idx = int(order_idx[1])
        margin_pp = float(probs[top1_idx] - probs[top2_idx]) * 100.0
        top2_name = CLASS_NAMES[top2_idx]

        with tab:
            st.markdown(
                f"""
                <div class="kpi-grid">
                    <div class="kpi-card">
                        <div class="kpi-label">Predição</div>
                        <div class="kpi-value">{res['pred_class']}</div>
                        <div class="kpi-sub">{spec['badge']}</div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-label">Confiança</div>
                        <div class="kpi-value">{res['confidence']:.1f}%</div>
                        <div class="kpi-sub">Probabilidade Softmax</div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-label">Margem 1ª vs 2ª</div>
                        <div class="kpi-value">+{margin_pp:.1f} p.p.</div>
                        <div class="kpi-sub">vs. {top2_name} ({float(probs[top2_idx])*100:.1f}%)</div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-label">Latência (CPU)</div>
                        <div class="kpi-value">{res['latency_ms']:.0f} ms</div>
                        <div class="kpi-sub">Acc TCC: {spec['tcc_acc']:.2f}%</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            t_col1, t_col2 = st.columns([1.15, 1.25], gap="large")
            with t_col1:
                if enable_gradcam and m_name in gradcams:
                    ic1, ic2 = st.columns(2, gap="small")
                    ic1.image(resized_pil, caption="Entrada (224×224)", width="stretch")
                    ic2.image(gradcams[m_name], caption=f"Grad-CAM · {m_name}", width="stretch")
                else:
                    st.image(resized_pil, caption=f"Entrada · {m_name}", width="stretch")
                st.caption(
                    f"**Paradigma:** {spec['paradigm']} · **Camada Grad-CAM:** `{spec['gradcam_layer']}` · "
                    f"**Parâmetros:** `{spec['params']:,}` · **Peso:** `{spec['size_mb']:.1f} MB`"
                )
                st.caption(str(spec["summary"]))

            with t_col2:
                df_ind = pd.DataFrame(
                    {
                        "Classe": CLASS_NAMES,
                        "Probabilidade (%)": [round(float(p) * 100.0, 2) for p in probs],
                    }
                ).sort_values("Probabilidade (%)", ascending=True)
                ind_chart = (
                    alt.Chart(df_ind)
                    .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                    .encode(
                        x=alt.X("Probabilidade (%):Q", scale=alt.Scale(domain=[0, 108]), title="Probabilidade (%)"),
                        y=alt.Y("Classe:N", sort="-x", title=None),
                        color=alt.condition(
                            alt.datum.Classe == res["pred_class"],
                            alt.value("#1B6B4A"),
                            alt.value("#CBD5E1"),
                        ),
                        tooltip=["Classe", alt.Tooltip("Probabilidade (%):Q", format=".2f")],
                    )
                    .properties(height=240)
                )
                text = ind_chart.mark_text(align="left", dx=5, fontWeight="bold").encode(
                    text=alt.Text("Probabilidade (%):Q", format=".2f")
                )
                st.altair_chart(ind_chart + text, width="stretch")

    # Seção 4 — Comparativo entre arquiteturas selecionadas
    st.markdown("#### 4. Comparativo entre Arquiteturas")

    chart_rows = []
    summary_rows = []
    for res in results:
        m_name = res["model_name"]
        spec = MODEL_SPECS[m_name]
        summary_rows.append(
            {
                "Arquitetura": m_name,
                "Predição": res["pred_class"],
                "Confiança (%)": round(res["confidence"], 2),
                "Latência (ms)": round(res["latency_ms"], 1),
                "Peso (MB)": spec["size_mb"],
                "F1 no TCC (%)": spec["tcc_f1"],
            }
        )
        for idx, cls_name in enumerate(CLASS_NAMES):
            chart_rows.append(
                {
                    "Arquitetura": m_name,
                    "Classe": cls_name,
                    "Probabilidade (%)": round(float(res["probabilities"][idx]) * 100.0, 2),
                }
            )

    df_chart = pd.DataFrame(chart_rows)
    df_summary = pd.DataFrame(summary_rows)

    comp_chart = (
        alt.Chart(df_chart)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("Classe:N", title="Classe de Distúrbio", sort=CLASS_NAMES, axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("Arquitetura:N", sort=selected_models),
            y=alt.Y("Probabilidade (%):Q", scale=alt.Scale(domain=[0, 105]), title="Probabilidade (%)"),
            color=alt.Color(
                "Arquitetura:N",
                sort=selected_models,
                scale=alt.Scale(
                    range=["#1B6B4A", "#2563EB", "#D97706", "#7C3AED", "#64748B"]
                ),
            ),
            tooltip=["Arquitetura", "Classe", alt.Tooltip("Probabilidade (%):Q", format=".2f")],
        )
        .properties(height=280)
        .configure_axis(labelFontSize=12, titleFontSize=12)
        .configure_legend(orient="top", title=None)
    )
    st.altair_chart(comp_chart, width="stretch")

    st.dataframe(
        df_summary,
        width="stretch",
        hide_index=True,
        column_config={
            "Confiança (%)": st.column_config.ProgressColumn(
                "Confiança (%)", format="%.2f%%", min_value=0, max_value=100
            ),
            "Latência (ms)": st.column_config.NumberColumn("Latência (ms)", format="%.1f ms"),
            "Peso (MB)": st.column_config.NumberColumn("Peso (MB)", format="%.1f MB"),
            "F1 no TCC (%)": st.column_config.NumberColumn("F1 TCC (%)", format="%.2f%%"),
        },
    )


# ---------------------------------------------------------------------------
# Aba 2 — Resultados do TCC (Benchmark Interativo)
# ---------------------------------------------------------------------------
def _render_benchmark_tab() -> None:
    st.markdown(
        """
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">Melhor Acurácia Global</div>
                <div class="kpi-value">93,36%</div>
                <div class="kpi-sub">MobileNetV3Large (Ensemble 5-Fold)</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Melhor F1-Score Macro</div>
                <div class="kpi-value">91,87%</div>
                <div class="kpi-sub">Equivalente à EfficientNetB0 (91,59%)</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Acerto em Fungos</div>
                <div class="kpi-value">&gt; 95%</div>
                <div class="kpi-sub">Glomerella (96,69%) · Sarna (95,25%)</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Menor Tempo / Fold</div>
                <div class="kpi-value">33,65 min</div>
                <div class="kpi-sub">57,4% mais rápida que EfficientNetB0</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    df_rank_rows = []
    for name, spec in MODEL_SPECS.items():
        df_rank_rows.append(
            {
                "Modelo": name,
                "Acurácia (%)": spec["tcc_acc"],
                "F1-Macro (%)": spec["tcc_f1"],
                "Precisão (%)": spec["tcc_prec"],
                "Recall (%)": spec["tcc_rec"],
                "Min/Fold": spec["fold_time_min"],
                "DP (min)": spec["fold_std_min"],
                "Total (min)": spec["total_time_min"],
                "Params (M)": round(float(spec["params"]) / 1e6, 2),
                "Peso (MB)": spec["size_mb"],
            }
        )
    df_rank = pd.DataFrame(df_rank_rows)
    model_order = list(MODEL_SPECS.keys())

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("#### Ranking Global (Teste Cego 10%)")
        df_melt = df_rank.melt(
            id_vars=["Modelo"],
            value_vars=["Acurácia (%)", "F1-Macro (%)"],
            var_name="Métrica",
            value_name="Valor (%)",
        )
        rank_chart = (
            alt.Chart(df_melt)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Modelo:N", sort=model_order, title=None, axis=alt.Axis(labelAngle=-14)),
                xOffset="Métrica:N",
                y=alt.Y("Valor (%):Q", scale=alt.Scale(domain=[0, 100])),
                color=alt.Color(
                    "Métrica:N", scale=alt.Scale(range=["#1B6B4A", "#D97706"])
                ),
                tooltip=["Modelo", "Métrica", alt.Tooltip("Valor (%):Q", format=".2f")],
            )
            .properties(height=300)
            .configure_legend(orient="top", title=None)
        )
        st.altair_chart(rank_chart, width="stretch")

    with c2:
        st.markdown("#### Eficiência: F1-Macro × Tempo/Fold")
        label_offsets = {
            "MobileNetV3Large": (12, -18),
            "EfficientNetB0": (0, 22),
            "DenseNet121": (-4, -18),
            "ResNet50": (-52, 2),
            "VGG16": (0, 24),
        }
        scatter = (
            alt.Chart(df_rank)
            .mark_circle(opacity=0.90, stroke="#123325", strokeWidth=1.2)
            .encode(
                x=alt.X("Min/Fold:Q", title="Tempo Médio por Fold (min) — menor é melhor", scale=alt.Scale(domain=[22, 102])),
                y=alt.Y("F1-Macro (%):Q", title="F1-Score Macro (%)", scale=alt.Scale(domain=[68, 97])),
                size=alt.Size(
                    "Params (M):Q",
                    scale=alt.Scale(range=[180, 1100]),
                    legend=alt.Legend(title="Parâmetros (M)", orient="bottom"),
                ),
                color=alt.Color(
                    "Modelo:N",
                    sort=model_order,
                    scale=alt.Scale(range=["#1B6B4A", "#2563EB", "#D97706", "#7C3AED", "#64748B"]),
                    legend=None,
                ),
                tooltip=[
                    "Modelo",
                    alt.Tooltip("F1-Macro (%):Q", format=".2f"),
                    alt.Tooltip("Acurácia (%):Q", format=".2f"),
                    alt.Tooltip("Min/Fold:Q", format=".2f"),
                    alt.Tooltip("Params (M):Q", format=".2f"),
                ],
            )
            .properties(height=300)
        )
        text_layers = [
            alt.Chart(df_rank[df_rank["Modelo"] == m])
            .mark_text(
                fontSize=11,
                fontWeight="bold",
                color="#16241C",
                dx=dx,
                dy=dy,
                align="center",
            )
            .encode(
                x="Min/Fold:Q",
                y="F1-Macro (%):Q",
                text="Modelo:N",
            )
            for m, (dx, dy) in label_offsets.items()
        ]
        st.altair_chart(alt.layer(scatter, *text_layers), width="stretch")

    c3, c4 = st.columns([1.35, 1.0], gap="large")
    with c3:
        st.markdown("#### F1-Score (%) por Classe (Tabela 2)")
        heat_rows = [
            {"Arquitetura": m, "Classe": c, "F1 (%)": val}
            for m, cmap in TCC_F1_BY_CLASS.items()
            for c, val in cmap.items()
        ]
        df_heat = pd.DataFrame(heat_rows)
        base_heat = alt.Chart(df_heat).encode(
            x=alt.X("Classe:N", sort=CLASS_NAMES, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Arquitetura:N", sort=model_order, title=None),
        )
        rects = base_heat.mark_rect(cornerRadius=4).encode(
            color=alt.Color(
                "F1 (%):Q",
                scale=alt.Scale(scheme="greens", domain=[60, 98]),
                legend=alt.Legend(title="F1 (%)"),
            ),
            tooltip=["Arquitetura", "Classe", alt.Tooltip("F1 (%):Q", format=".2f")],
        )
        htext = base_heat.mark_text(fontSize=12, fontWeight="bold").encode(
            text=alt.Text("F1 (%):Q", format=".2f"),
            color=alt.condition(alt.datum["F1 (%)"] > 85, alt.value("white"), alt.value("#16241C")),
        )
        st.altair_chart((rects + htext).properties(height=265), width="stretch")

    with c4:
        st.markdown("#### Distribuição do Dataset (Quadro 5)")
        df_dist = pd.DataFrame(
            [{"Classe": k, "Amostras": v} for k, v in DATASET_DISTRIBUTION.items()]
        )
        dist_chart = (
            alt.Chart(df_dist)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color="#1B6B4A")
            .encode(
                x=alt.X("Classe:N", sort="-y", title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("Amostras:Q", title="Nº de Patches (224×224)"),
                tooltip=["Classe", "Amostras"],
            )
            .properties(height=230)
        )
        st.altair_chart(dist_chart, width="stretch")
        st.caption(
            "Total: **32.384 fragmentos**. O desbalanceamento (Sarna 3× maior que Magnésio) "
            "motivou o *Random Undersampling* dinâmico na gravação dos TFRecords de treino."
        )

    st.markdown("#### Tabela Consolidada de Métricas e Custo Computacional")
    st.dataframe(df_rank, width="stretch", hide_index=True)

    with st.expander("🖼️ Galeria de Figuras Originais da Monografia (Matrizes de Confusão & Curvas)", expanded=False):
        g1, g2 = st.columns(2)
        if (FIGURES_DIR / "matriz_mobilenetv3.png").exists():
            g1.image(str(FIGURES_DIR / "matriz_mobilenetv3.png"), caption="Matriz de Confusão — MobileNetV3Large", width="stretch")
        if (FIGURES_DIR / "matriz_efficientnetb0.png").exists():
            g2.image(str(FIGURES_DIR / "matriz_efficientnetb0.png"), caption="Matriz de Confusão — EfficientNetB0", width="stretch")
        if (FIGURES_DIR / "curvas_mobilenetv3.png").exists():
            st.image(str(FIGURES_DIR / "curvas_mobilenetv3.png"), caption="Curvas de Aprendizado (Fine-Tuning) — MobileNetV3Large", width="stretch")
        if (FIGURES_DIR / "curvas_efficientnetb0.png").exists():
            st.image(str(FIGURES_DIR / "curvas_efficientnetb0.png"), caption="Curvas de Aprendizado (Fine-Tuning) — EfficientNetB0", width="stretch")


# ---------------------------------------------------------------------------
# Aba 3 — Metodologia & Arquitetura
# ---------------------------------------------------------------------------
def _render_methodology_tab() -> None:
    st.markdown("#### Fluxo Ponta a Ponta do Pipeline")

    pipeline_svg = """
    <div style="background:#FFFFFF; border:1px solid #DCE8DF; border-radius:14px; padding:16px 18px; margin-bottom:1.1rem; box-shadow:0 2px 10px rgba(18,51,37,0.04);">
    <svg viewBox="0 0 1120 350" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Fluxograma ponta a ponta do pipeline de treinamento e inferência">
      <defs>
        <marker id="arrow-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#1B6B4A"/>
        </marker>
        <marker id="arrow-amber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#D97706"/>
        </marker>
      </defs>

      <!-- Faixa 1: Treinamento Offline -->
      <rect x="10" y="10" width="1100" height="142" rx="14" fill="#F4F8F5" stroke="#D1E3D7" stroke-width="1.5"/>
      <text x="28" y="34" font-family="sans-serif" font-size="11.5" font-weight="700" fill="#1B6B4A" letter-spacing="0.8">
        FAIXA 1 · TREINAMENTO OFFLINE (GOOGLE COLAB · GPU NVIDIA L4)
      </text>

      <!-- Step 1 -->
      <rect x="28" y="48" width="235" height="86" rx="10" fill="#FFFFFF" stroke="#B7D2C0" stroke-width="1.5"/>
      <rect x="28" y="48" width="235" height="26" rx="10" fill="#1B6B4A"/>
      <rect x="28" y="62" width="235" height="12" fill="#1B6B4A"/>
      <text x="42" y="65" font-family="sans-serif" font-size="12" font-weight="700" fill="#FFFFFF">1. Imagens &amp; Segmentação</text>
      <text x="42" y="92" font-family="sans-serif" font-size="11.5" fill="#1E3327">Base Nachtigall (2016) + SAM</text>
      <text x="42" y="110" font-family="sans-serif" font-size="11" fill="#4A6355">32.384 patches 224×224 (5 classes)</text>

      <!-- Arrow 1->2 -->
      <line x1="263" y1="91" x2="293" y2="91" stroke="#1B6B4A" stroke-width="2.2" marker-end="url(#arrow-green)"/>

      <!-- Step 2 -->
      <rect x="298" y="48" width="235" height="86" rx="10" fill="#FFFFFF" stroke="#B7D2C0" stroke-width="1.5"/>
      <rect x="298" y="48" width="235" height="26" rx="10" fill="#1B6B4A"/>
      <rect x="298" y="62" width="235" height="12" fill="#1B6B4A"/>
      <text x="312" y="65" font-family="sans-serif" font-size="12" font-weight="700" fill="#FFFFFF">2. Validação Estratificada</text>
      <text x="312" y="92" font-family="sans-serif" font-size="11.5" fill="#1E3327">Hold-out cego de 10% isolado</text>
      <text x="312" y="110" font-family="sans-serif" font-size="11" fill="#4A6355">5-Fold Cross-Validation nos 90%</text>

      <!-- Arrow 2->3 -->
      <line x1="533" y1="91" x2="563" y2="91" stroke="#1B6B4A" stroke-width="2.2" marker-end="url(#arrow-green)"/>

      <!-- Step 3 -->
      <rect x="568" y="48" width="235" height="86" rx="10" fill="#FFFFFF" stroke="#B7D2C0" stroke-width="1.5"/>
      <rect x="568" y="48" width="235" height="26" rx="10" fill="#1B6B4A"/>
      <rect x="568" y="62" width="235" height="12" fill="#1B6B4A"/>
      <text x="582" y="65" font-family="sans-serif" font-size="12" font-weight="700" fill="#FFFFFF">3. Pipeline ETL (TFRecords)</text>
      <text x="582" y="92" font-family="sans-serif" font-size="11.5" fill="#1E3327">Random Undersampling no treino</text>
      <text x="582" y="110" font-family="sans-serif" font-size="11" fill="#4A6355">Parsing CPU + tf.data.AUTOTUNE</text>

      <!-- Arrow 3->4 -->
      <line x1="803" y1="91" x2="833" y2="91" stroke="#1B6B4A" stroke-width="2.2" marker-end="url(#arrow-green)"/>

      <!-- Step 4 -->
      <rect x="838" y="48" width="252" height="86" rx="10" fill="#FFFFFF" stroke="#B7D2C0" stroke-width="1.5"/>
      <rect x="838" y="48" width="252" height="26" rx="10" fill="#0F3D2B"/>
      <rect x="838" y="62" width="252" height="12" fill="#0F3D2B"/>
      <text x="852" y="65" font-family="sans-serif" font-size="12" font-weight="700" fill="#FFFFFF">4. Transfer Learning (2 Fases)</text>
      <text x="852" y="92" font-family="sans-serif" font-size="11.5" fill="#1E3327">Augmentation on-the-fly na GPU</text>
      <text x="852" y="110" font-family="sans-serif" font-size="11" fill="#4A6355">Warm-up (20 ep) + Fine-Tuning (80 ep)</text>

      <!-- Connector Faixa 1 -> Faixa 2 -->
      <path d="M 964 134 L 964 170 Q 964 176 958 176 L 152 176 Q 146 176 146 182 L 146 218"
            fill="none" stroke="#D97706" stroke-width="2.3" stroke-dasharray="6,4" marker-end="url(#arrow-amber)"/>
      <rect x="448" y="164" width="224" height="23" rx="11" fill="#FEF3C7" stroke="#F59E0B" stroke-width="1"/>
      <text x="560" y="179" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="700" fill="#92400E">
        EXPORTAÇÃO DOS PESOS (.KERAS)
      </text>

      <!-- Faixa 2: Avaliação & Inferência Online -->
      <rect x="10" y="196" width="1100" height="142" rx="14" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.5"/>
      <text x="28" y="218" font-family="sans-serif" font-size="11.5" font-weight="700" fill="#0F3D2B" letter-spacing="0.8">
        FAIXA 2 · AVALIAÇÃO &amp; INFERÊNCIA ONLINE (APLICAÇÃO STREAMLIT)
      </text>

      <!-- Step 5 -->
      <rect x="28" y="232" width="235" height="86" rx="10" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.5"/>
      <rect x="28" y="232" width="235" height="26" rx="10" fill="#0F3D2B"/>
      <rect x="28" y="246" width="235" height="12" fill="#0F3D2B"/>
      <text x="42" y="249" font-family="sans-serif" font-size="12" font-weight="700" fill="#FFFFFF">5. Avaliação Ensemble</text>
      <text x="42" y="276" font-family="sans-serif" font-size="11.5" fill="#1E3327">Softmax Voting entre 5 folds</text>
      <text x="42" y="294" font-family="sans-serif" font-size="11" fill="#475569">Melhor resultado: 93,36% Acurácia</text>

      <!-- Arrow 5->6 -->
      <line x1="263" y1="275" x2="293" y2="275" stroke="#1B6B4A" stroke-width="2.2" marker-end="url(#arrow-green)"/>

      <!-- Step 6 -->
      <rect x="298" y="232" width="235" height="86" rx="10" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.5"/>
      <rect x="298" y="232" width="235" height="26" rx="10" fill="#2563EB"/>
      <rect x="298" y="246" width="235" height="12" fill="#2563EB"/>
      <text x="312" y="249" font-family="sans-serif" font-size="12" font-weight="700" fill="#FFFFFF">6. Otimização de Modelos</text>
      <text x="312" y="276" font-family="sans-serif" font-size="11.5" fill="#1E3327">Remoção do estado Adam</text>
      <text x="312" y="294" font-family="sans-serif" font-size="11" fill="#475569">588,5 → 214,9 MB (diff 0,0)</text>

      <!-- Arrow 6->7 -->
      <line x1="533" y1="275" x2="563" y2="275" stroke="#1B6B4A" stroke-width="2.2" marker-end="url(#arrow-green)"/>

      <!-- Step 7 -->
      <rect x="568" y="232" width="235" height="86" rx="10" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.5"/>
      <rect x="568" y="232" width="235" height="26" rx="10" fill="#1B6B4A"/>
      <rect x="568" y="246" width="235" height="12" fill="#1B6B4A"/>
      <text x="582" y="249" font-family="sans-serif" font-size="12" font-weight="700" fill="#FFFFFF">7. Inferência em Tempo Real</text>
      <text x="582" y="276" font-family="sans-serif" font-size="11.5" fill="#1E3327">Upload, Ctrl+V &amp; recorte 1:1</text>
      <text x="582" y="294" font-family="sans-serif" font-size="11" fill="#475569">preprocess_input específico / CNN</text>

      <!-- Arrow 7->8 -->
      <line x1="803" y1="275" x2="833" y2="275" stroke="#1B6B4A" stroke-width="2.2" marker-end="url(#arrow-green)"/>

      <!-- Step 8 -->
      <rect x="838" y="232" width="252" height="86" rx="10" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.5"/>
      <rect x="838" y="232" width="252" height="26" rx="10" fill="#D97706"/>
      <rect x="838" y="246" width="252" height="12" fill="#D97706"/>
      <text x="852" y="249" font-family="sans-serif" font-size="12" font-weight="700" fill="#FFFFFF">8. Diagnóstico &amp; XAI</text>
      <text x="852" y="276" font-family="sans-serif" font-size="11.5" fill="#1E3327">Consenso + Ficha Agronômica</text>
      <text x="852" y="294" font-family="sans-serif" font-size="11" fill="#475569">Grad-CAM pré-Softmax (cacheado)</text>
    </svg>
    </div>
    """
    st.iframe(
        f"""<!DOCTYPE html>
<html>
<head><meta charset="utf-8"><style>
    html, body {{ margin: 0; padding: 0; background: transparent; overflow: hidden; }}
</style></head>
<body>{pipeline_svg}</body>
</html>""",
        height=378,
    )

    st.markdown(
        """
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">Resolução / Cabeça</div>
                <div class="kpi-value">224×224</div>
                <div class="kpi-sub">GAP → Dense(512, L2) → Dropout(0,5)</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Warm-up (Fase 1)</div>
                <div class="kpi-value">20 épocas</div>
                <div class="kpi-sub">Adam 1e-4 · base congelada</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Fine-Tuning (Fase 2)</div>
                <div class="kpi-value">80 épocas</div>
                <div class="kpi-sub">Adam 1e-5 · 50% topo descongelado</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Otimização Produção</div>
                <div class="kpi-value">−63,5%</div>
                <div class="kpi-sub">588,5 MB → 214,9 MB (diff 0,0)</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### Especificações Técnicas das 5 Arquiteturas")
    tech_rows = [
        {
            "Arquitetura": name,
            "Paradigma": spec["paradigm"],
            "Parâmetros": f"{spec['params']:,}",
            "Original (MB)": spec["orig_size_mb"],
            "Inferência (MB)": spec["size_mb"],
            "Camada Grad-CAM": spec["gradcam_layer"],
        }
        for name, spec in MODEL_SPECS.items()
    ]
    st.dataframe(pd.DataFrame(tech_rows), width="stretch", hide_index=True)

    st.markdown(
        """
        #### Engenharia da Aplicação Web
        - **Pré-processamento fiel ao treino:** `VGG16` e `ResNet50` usam BGR + subtração média ImageNet; `DenseNet121` usa padronização por canal; `MobileNetV3Large` e `EfficientNetB0` aplicam normalização interna no próprio grafo.
        - **Remoção do estado do otimizador Adam:** os pesos em `models/` mantêm precisão `float32` idêntica (`max_diff = 0.0`), reduzindo o total de **588,5 MB para 214,9 MB**.
        - **Explicabilidade Grad-CAM sem saturação:** o cálculo usa os logits pré-Softmax (Selvaraju et al., 2017) com cache do grafo Keras e do mapa bruto por imagem, permitindo ajustar a opacidade e alternar abas instantaneamente.
        - **Entrada unificada e recorte sob demanda:** um único componente aceita clique, arrastar e soltar ou `Ctrl+V`; imagens maiores que `260 px` abrem um recorte 1:1 diretamente sobre a folha e só executam as redes mediante confirmação explícita.
        """
    )


# ---------------------------------------------------------------------------
# Execução Principal
# ---------------------------------------------------------------------------
def main() -> None:
    _init_session_state()
    _render_hero()
    selected_models, enable_gradcam, alpha = _render_sidebar()

    tab_param = st.query_params.get("tab", "")
    tab_labels = ["🔬 Diagnóstico Interativo", "📊 Resultados do TCC", "📘 Metodologia & Arquitetura"]
    default_idx = {"benchmark": 1, "metodologia": 2}.get(tab_param, 0)

    if default_idx == 0:
        tab1, tab2, tab3 = st.tabs(tab_labels)
        with tab1:
            _render_diagnosis_tab(selected_models, enable_gradcam, alpha)
        with tab2:
            _render_benchmark_tab()
        with tab3:
            _render_methodology_tab()
    elif default_idx == 1:
        tab2, tab1, tab3 = st.tabs([tab_labels[1], tab_labels[0], tab_labels[2]])
        with tab2:
            _render_benchmark_tab()
        with tab1:
            _render_diagnosis_tab(selected_models, enable_gradcam, alpha)
        with tab3:
            _render_methodology_tab()
    else:
        tab3, tab1, tab2 = st.tabs([tab_labels[2], tab_labels[0], tab_labels[1]])
        with tab3:
            _render_methodology_tab()
        with tab1:
            _render_diagnosis_tab(selected_models, enable_gradcam, alpha)
        with tab2:
            _render_benchmark_tab()

    st.markdown(
        f"""
        <div class="app-footer">
            Desenvolvido por <strong>Felipe José Aleixo Coltri</strong> · UTFPR Campus Pato Branco (2026) ·
            <a href="{GITHUB_URL}" target="_blank">GitHub</a> ·
            <a href="{MONOGRAFIA_URL}" target="_blank">Monografia (PDF)</a> ·
            Licença CC BY 4.0
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
