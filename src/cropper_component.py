"""Componente interativo Streamlit v2 para recorte quadrado diretamente sobre a imagem.

Permite arrastar e redimensionar o quadrado 1:1 sem acionar reruns no Python — a inferência
só executa quando o usuário clica em "Analisar região selecionada" ou "Analisar imagem inteira".
"""

from __future__ import annotations

import base64
import io
from typing import Any

import streamlit as st
from PIL import Image

_CROPPER_HTML = """
<div class="crop-card">
    <div class="crop-head">
        <div>
            <div class="crop-title">✂️ Recorte da região de interesse</div>
            <div class="crop-hint">
                Ajuste o enquadramento sobre a lesão e clique em <strong>Analisar recorte</strong>.
            </div>
        </div>
    </div>

    <div class="crop-stage-wrap">
        <div id="crop-stage" class="crop-stage">
            <img id="crop-img" class="crop-img" alt="Imagem para recorte" draggable="false" />
            <div id="crop-box" class="crop-box">
                <div class="crop-grid-h1"></div>
                <div class="crop-grid-h2"></div>
                <div class="crop-grid-v1"></div>
                <div class="crop-grid-v2"></div>
                <div class="crop-handle nw" data-handle="nw"></div>
                <div class="crop-handle ne" data-handle="ne"></div>
                <div class="crop-handle sw" data-handle="sw"></div>
                <div class="crop-handle se" data-handle="se"></div>
            </div>
        </div>
    </div>

    <div class="crop-footer">
        <div id="crop-readout" class="crop-readout">Recorte: —</div>
        <div class="crop-actions">
            <button id="crop-full-btn" type="button" class="c-btn c-btn-secondary">Imagem inteira</button>
            <button id="crop-apply-btn" type="button" class="c-btn c-btn-primary">🔍 Analisar recorte</button>
        </div>
    </div>
</div>
"""

_CROPPER_CSS = """
.crop-card {
    background: #F6FAF7;
    border: 1px solid #D3E4D9;
    border-radius: 14px;
    padding: 0.95rem 1.1rem;
    font-family: "Source Sans Pro", -apple-system, BlinkMacSystemFont, sans-serif;
    box-sizing: border-box;
}
.crop-head {
    margin-bottom: 0.65rem;
}
.crop-title {
    font-size: 0.98rem;
    font-weight: 700;
    color: #123325;
}
.crop-hint {
    font-size: 0.80rem;
    color: #466052;
    margin-top: 0.12rem;
    line-height: 1.35;
}
.crop-stage-wrap {
    display: flex;
    justify-content: center;
    align-items: center;
    background: #101E17;
    border-radius: 10px;
    padding: 0.55rem;
    overflow: hidden;
    user-select: none;
    touch-action: none;
}
.crop-stage {
    position: relative;
    display: inline-block;
    overflow: hidden;
    line-height: 0;
    cursor: crosshair;
    border-radius: 4px;
}
.crop-img {
    display: block;
    max-height: 430px;
    max-width: 100%;
    width: auto;
    height: auto;
    pointer-events: none;
    user-select: none;
}
.crop-box {
    position: absolute;
    box-sizing: border-box;
    border: 2px solid #22C55E;
    box-shadow: 0 0 0 9999px rgba(8, 22, 15, 0.54);
    cursor: move;
}
.crop-grid-h1, .crop-grid-h2, .crop-grid-v1, .crop-grid-v2 {
    position: absolute;
    pointer-events: none;
    background: rgba(255, 255, 255, 0.28);
}
.crop-grid-h1 { left: 0; right: 0; top: 33.33%; height: 1px; }
.crop-grid-h2 { left: 0; right: 0; top: 66.66%; height: 1px; }
.crop-grid-v1 { top: 0; bottom: 0; left: 33.33%; width: 1px; }
.crop-grid-v2 { top: 0; bottom: 0; left: 66.66%; width: 1px; }
.crop-handle {
    position: absolute;
    width: 14px;
    height: 14px;
    background: #FFFFFF;
    border: 2px solid #16A34A;
    border-radius: 3px;
    box-sizing: border-box;
    z-index: 3;
}
.crop-handle.nw { left: -7px; top: -7px; cursor: nwse-resize; }
.crop-handle.ne { right: -7px; top: -7px; cursor: nesw-resize; }
.crop-handle.sw { left: -7px; bottom: -7px; cursor: nesw-resize; }
.crop-handle.se { right: -7px; bottom: -7px; cursor: nwse-resize; }

.crop-footer {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.65rem;
    margin-top: 0.72rem;
}
.crop-readout {
    font-size: 0.80rem;
    font-weight: 600;
    color: #2E4639;
}
.crop-actions {
    display: flex;
    flex-wrap: wrap;
    gap: 0.55rem;
}
.c-btn {
    border-radius: 8px;
    padding: 0.44rem 1.0rem;
    font-size: 0.84rem;
    font-weight: 700;
    cursor: pointer;
    transition: all 0.15s ease;
    border: 1px solid transparent;
}
.c-btn-primary {
    background: #1B6B4A;
    color: #FFFFFF;
    border-color: #1B6B4A;
}
.c-btn-primary:hover {
    background: #14543A;
    border-color: #14543A;
}
.c-btn-secondary {
    background: #FFFFFF;
    color: #1B6B4A;
    border-color: #98C2AC;
}
.c-btn-secondary:hover {
    background: #E8F3EC;
    border-color: #1B6B4A;
}
"""

_CROPPER_JS = """
export default function(component) {
    const { data, setTriggerValue, parentElement } = component;
    const stage = parentElement.querySelector("#crop-stage");
    const imgEl = parentElement.querySelector("#crop-img");
    const boxEl = parentElement.querySelector("#crop-box");
    const readoutEl = parentElement.querySelector("#crop-readout");
    const applyBtn = parentElement.querySelector("#crop-apply-btn");
    const fullBtn = parentElement.querySelector("#crop-full-btn");

    const imgW = (data && data.imgW) || 1;
    const imgH = (data && data.imgH) || 1;
    const initNorm = (data && data.box) || null;

    // Estado interno do quadrado em pixels exibidos
    let dispW = 0;
    let dispH = 0;
    let x = 0;
    let y = 0;
    let size = 100;
    let dragMode = null; // 'move' | 'nw' | 'ne' | 'sw' | 'se'
    let startClientX = 0;
    let startClientY = 0;
    let startX = 0;
    let startY = 0;
    let startSize = 0;
    const MIN_PX = 40;

    function clampBox(nx, ny, nsize) {
        const maxSide = Math.min(dispW, dispH);
        const s = Math.max(Math.min(MIN_PX, maxSide), Math.min(nsize, maxSide));
        const cx = Math.max(0, Math.min(nx, dispW - s));
        const cy = Math.max(0, Math.min(ny, dispH - s));
        return { x: cx, y: cy, size: s };
    }

    function renderBox() {
        if (!boxEl || dispW <= 0 || dispH <= 0) return;
        boxEl.style.left = `${x}px`;
        boxEl.style.top = `${y}px`;
        boxEl.style.width = `${size}px`;
        boxEl.style.height = `${size}px`;

        const pxSide = Math.round((size / dispW) * imgW);
        if (readoutEl) {
            readoutEl.textContent = `Recorte: ${pxSide} × ${pxSide} px → 224 × 224 px`;
        }
    }

    function syncInitialBox() {
        const rect = imgEl.getBoundingClientRect();
        dispW = rect.width;
        dispH = rect.height;
        if (dispW <= 0 || dispH <= 0) return;

        if (initNorm && initNorm.length === 4) {
            const nx0 = initNorm[0] * dispW;
            const ny0 = initNorm[1] * dispH;
            const ns = Math.min((initNorm[2] - initNorm[0]) * dispW, (initNorm[3] - initNorm[1]) * dispH);
            const c = clampBox(nx0, ny0, ns);
            x = c.x; y = c.y; size = c.size;
        } else {
            const s = Math.min(dispW, dispH) * 0.55;
            const c = clampBox((dispW - s) / 2, (dispH - s) / 2, s);
            x = c.x; y = c.y; size = c.size;
        }
        renderBox();
    }

    function onPointerDownBox(e) {
        if (e.button !== 0 && e.pointerType === "mouse") return;
        e.preventDefault();
        e.stopPropagation();
        const handle = e.target.getAttribute("data-handle");
        dragMode = handle || "move";
        startClientX = e.clientX;
        startClientY = e.clientY;
        startX = x;
        startY = y;
        startSize = size;
    }

    function onStagePointerDown(e) {
        if (e.target === boxEl || boxEl.contains(e.target)) return;
        const rect = stage.getBoundingClientRect();
        const clickX = e.clientX - rect.left;
        const clickY = e.clientY - rect.top;
        const c = clampBox(clickX - size / 2, clickY - size / 2, size);
        x = c.x; y = c.y; size = c.size;
        renderBox();
    }

    function onPointerMove(e) {
        if (!dragMode) return;
        const dx = e.clientX - startClientX;
        const dy = e.clientY - startClientY;

        if (dragMode === "move") {
            const c = clampBox(startX + dx, startY + dy, startSize);
            x = c.x; y = c.y; size = c.size;
        } else if (dragMode === "se") {
            const delta = Math.abs(dx) > Math.abs(dy) ? dx : dy;
            const maxS = Math.min(dispW - startX, dispH - startY);
            const s = Math.max(Math.min(MIN_PX, maxS), Math.min(startSize + delta, maxS));
            x = startX; y = startY; size = s;
        } else if (dragMode === "nw") {
            const anchorX = startX + startSize;
            const anchorY = startY + startSize;
            const delta = Math.abs(dx) > Math.abs(dy) ? -dx : -dy;
            const maxS = Math.min(anchorX, anchorY);
            const s = Math.max(Math.min(MIN_PX, maxS), Math.min(startSize + delta, maxS));
            x = anchorX - s; y = anchorY - s; size = s;
        } else if (dragMode === "ne") {
            const anchorX = startX;
            const anchorY = startY + startSize;
            const delta = Math.abs(dx) > Math.abs(dy) ? dx : -dy;
            const maxS = Math.min(dispW - anchorX, anchorY);
            const s = Math.max(Math.min(MIN_PX, maxS), Math.min(startSize + delta, maxS));
            x = anchorX; y = anchorY - s; size = s;
        } else if (dragMode === "sw") {
            const anchorX = startX + startSize;
            const anchorY = startY;
            const delta = Math.abs(dx) > Math.abs(dy) ? -dx : dy;
            const maxS = Math.min(anchorX, dispH - anchorY);
            const s = Math.max(Math.min(MIN_PX, maxS), Math.min(startSize + delta, maxS));
            x = anchorX - s; y = anchorY; size = s;
        }
        renderBox();
    }

    function onPointerUp() {
        dragMode = null;
    }

    function onApplyClick() {
        if (dispW <= 0 || dispH <= 0) return;
        const x0 = Math.max(0, Math.min(1, x / dispW));
        const y0 = Math.max(0, Math.min(1, y / dispH));
        const x1 = Math.max(0, Math.min(1, (x + size) / dispW));
        const y1 = Math.max(0, Math.min(1, (y + size) / dispH));
        setTriggerValue("crop_action", {
            mode: "crop",
            x0, y0, x1, y1,
            ts: Date.now(),
        });
    }

    function onFullClick() {
        setTriggerValue("crop_action", {
            mode: "full",
            ts: Date.now(),
        });
    }

    function onResize() {
        const oldW = dispW;
        const oldH = dispH;
        const rect = imgEl.getBoundingClientRect();
        if (oldW > 0 && oldH > 0 && rect.width > 0 && rect.height > 0) {
            const nx = x / oldW;
            const ny = y / oldH;
            const ns = size / oldW;
            dispW = rect.width;
            dispH = rect.height;
            const c = clampBox(nx * dispW, ny * dispH, ns * dispW);
            x = c.x; y = c.y; size = c.size;
            renderBox();
        }
    }

    if (imgEl && data && data.dataUrl) {
        imgEl.onload = syncInitialBox;
        imgEl.src = data.dataUrl;
        if (imgEl.complete && imgEl.naturalWidth > 0) {
            syncInitialBox();
        }
    }

    if (boxEl) boxEl.addEventListener("pointerdown", onPointerDownBox);
    if (stage) stage.addEventListener("pointerdown", onStagePointerDown);
    if (applyBtn) applyBtn.addEventListener("click", onApplyClick);
    if (fullBtn) fullBtn.addEventListener("click", onFullClick);
    window.addEventListener("pointermove", onPointerMove);
    window.addEventListener("pointerup", onPointerUp);
    window.addEventListener("resize", onResize);

    return () => {
        if (boxEl) boxEl.removeEventListener("pointerdown", onPointerDownBox);
        if (stage) stage.removeEventListener("pointerdown", onStagePointerDown);
        if (applyBtn) applyBtn.removeEventListener("click", onApplyClick);
        if (fullBtn) fullBtn.removeEventListener("click", onFullClick);
        window.removeEventListener("pointermove", onPointerMove);
        window.removeEventListener("pointerup", onPointerUp);
        window.removeEventListener("resize", onResize);
    };
}
"""

_CROPPER_COMPONENT = None
if hasattr(st.components, "v2") and hasattr(st.components.v2, "component"):
    _CROPPER_COMPONENT = st.components.v2.component(
        "interactive_cropper",
        html=_CROPPER_HTML,
        css=_CROPPER_CSS,
        js=_CROPPER_JS,
    )


def default_centered_square(img_w: int, img_h: int, frac: float = 0.55) -> list[float]:
    """Retorna caixa quadrada 1:1 normalizada [x0, y0, x1, y1] centralizada na imagem."""
    side = min(img_w, img_h) * frac
    x0 = (img_w - side) / (2.0 * img_w)
    y0 = (img_h - side) / (2.0 * img_h)
    x1 = x0 + side / img_w
    y1 = y0 + side / img_h
    return [float(x0), float(y0), float(x1), float(y1)]


def _preview_data_url(image: Image.Image, max_side: int = 900) -> str:
    rgb = image.convert("RGB")
    w, h = rgb.size
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        rgb = rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=88)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def render_interactive_cropper(
    image: Image.Image,
    initial_box: list[float] | None = None,
    key: str = "lesion_cropper",
) -> dict[str, Any] | None:
    """Renderiza o quadrado arrastável/redimensionável sobre a imagem.

    Retorna {"mode": "crop"|"full", "box": [x0,y0,x1,y1]|None, "ts": int} quando
    o usuário clica em um dos botões de análise.
    """
    if _CROPPER_COMPONENT is None:
        return None

    img_w, img_h = image.size
    box = initial_box if (initial_box and len(initial_box) == 4) else default_centered_square(img_w, img_h)

    result = _CROPPER_COMPONENT(
        key=key,
        data={
            "dataUrl": _preview_data_url(image),
            "imgW": int(img_w),
            "imgH": int(img_h),
            "box": [float(v) for v in box],
        },
        on_crop_action_change=lambda: None,
    )
    payload = getattr(result, "crop_action", None)
    if not isinstance(payload, dict):
        return None

    mode = payload.get("mode")
    ts = payload.get("ts")
    if mode not in ("crop", "full") or not isinstance(ts, (int, float)):
        return None

    if mode == "crop":
        coords = [payload.get("x0"), payload.get("y0"), payload.get("x1"), payload.get("y1")]
        if any(not isinstance(v, (int, float)) for v in coords):
            return None
        return {
            "mode": "crop",
            "box": [float(v) for v in coords],
            "ts": int(ts),
        }
    return {"mode": "full", "box": None, "ts": int(ts)}
