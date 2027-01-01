"""Componente unificado Streamlit v2: Upload, Arrastar & Soltar e Ctrl+V em um único campo."""

from __future__ import annotations

import base64
from typing import Any

import streamlit as st

_INPUT_HTML = """
<div id="unified-dropzone" class="u-dropzone" tabindex="0">
    <input id="u-file-input" type="file" accept="image/jpeg,image/png,image/webp" hidden />
    <div class="u-icon">🌿</div>
    <div class="u-title">Envie, arraste ou cole uma imagem (<kbd>Ctrl+V</kbd>)</div>
    <div class="u-sub">Formatos JPG, PNG ou WebP</div>
    <div class="u-actions">
        <button id="u-pick-btn" type="button" class="u-btn u-btn-primary">📁 Escolher arquivo</button>
        <button id="u-paste-btn" type="button" class="u-btn u-btn-secondary">📋 Colar (Ctrl+V)</button>
    </div>
    <div id="u-status" class="u-status"></div>
</div>
"""

_INPUT_CSS = """
.u-dropzone {
    background: #F4F8F5;
    border: 1.8px dashed #82B39A;
    border-radius: 14px;
    padding: 1.05rem 1.25rem;
    text-align: center;
    cursor: pointer;
    transition: border-color 0.16s ease, background 0.16s ease, box-shadow 0.16s ease;
    font-family: "Source Sans Pro", -apple-system, BlinkMacSystemFont, sans-serif;
    box-sizing: border-box;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 0.30rem;
}
.u-dropzone:hover, .u-dropzone:focus, .u-dropzone.is-dragover {
    border-color: #1B6B4A;
    background: #E8F3EC;
    box-shadow: 0 0 0 3px rgba(27, 107, 74, 0.10);
    outline: none;
}
.u-icon {
    font-size: 1.45rem;
    line-height: 1.1;
}
.u-title {
    font-size: 0.96rem;
    font-weight: 700;
    color: #123325;
}
.u-title kbd {
    background: #FFFFFF;
    border: 1px solid #B6CFC0;
    border-bottom-width: 2px;
    border-radius: 5px;
    padding: 0.05rem 0.38rem;
    font-size: 0.80rem;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    color: #1B6B4A;
}
.u-sub {
    font-size: 0.78rem;
    color: #4D6658;
    line-height: 1.35;
}
.u-actions {
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 0.55rem;
    margin-top: 0.35rem;
}
.u-btn {
    border-radius: 8px;
    padding: 0.38rem 0.90rem;
    font-size: 0.82rem;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.15s ease;
    border: 1px solid transparent;
}
.u-btn-primary {
    background: #1B6B4A;
    color: #FFFFFF;
    border-color: #1B6B4A;
}
.u-btn-primary:hover {
    background: #14543A;
    border-color: #14543A;
}
.u-btn-secondary {
    background: #FFFFFF;
    color: #1B6B4A;
    border-color: #98C2AC;
}
.u-btn-secondary:hover {
    background: #E8F3EC;
    border-color: #1B6B4A;
}
.u-status {
    font-size: 0.76rem;
    color: #1B6B4A;
    min-height: 0.95rem;
    margin-top: 0.1rem;
}
"""

_INPUT_JS = """
export default function(component) {
    const { setTriggerValue, parentElement } = component;
    const zone = parentElement.querySelector("#unified-dropzone");
    const fileInput = parentElement.querySelector("#u-file-input");
    const pickBtn = parentElement.querySelector("#u-pick-btn");
    const pasteBtn = parentElement.querySelector("#u-paste-btn");
    const statusEl = parentElement.querySelector("#u-status");
    const MAX_DIM = 1600;

    function setStatus(msg, isError = false) {
        if (!statusEl) return;
        statusEl.textContent = msg;
        statusEl.style.color = isError ? "#B91C1C" : "#1B6B4A";
    }

    function encodeAndSend(fileOrBlob, filename, source) {
        if (!fileOrBlob) return;
        if (!fileOrBlob.type || !fileOrBlob.type.startsWith("image/")) {
            setStatus("Formato inválido. Envie JPG, PNG ou WebP.", true);
            return;
        }
        setStatus("Carregando imagem...");

        const objUrl = URL.createObjectURL(fileOrBlob);
        const img = new Image();
        img.onload = () => {
            try {
                let w = img.naturalWidth || img.width;
                let h = img.naturalHeight || img.height;
                let outDataUrl;

                if (Math.max(w, h) > MAX_DIM || fileOrBlob.type === "image/webp") {
                    const scale = Math.min(1, MAX_DIM / Math.max(w, h));
                    const tw = Math.max(1, Math.round(w * scale));
                    const th = Math.max(1, Math.round(h * scale));
                    const canvas = document.createElement("canvas");
                    canvas.width = tw;
                    canvas.height = th;
                    const ctx = canvas.getContext("2d");
                    ctx.fillStyle = "#FFFFFF";
                    ctx.fillRect(0, 0, tw, th);
                    ctx.drawImage(img, 0, 0, tw, th);
                    outDataUrl = canvas.toDataURL("image/jpeg", 0.92);
                } else {
                    const reader = new FileReader();
                    reader.onload = () => {
                        setStatus("Imagem recebida!");
                        setTriggerValue("picked", {
                            dataUrl: String(reader.result),
                            name: filename || "imagem.png",
                            source,
                            ts: Date.now(),
                        });
                    };
                    reader.onerror = () => setStatus("Falha ao ler a imagem.", true);
                    reader.readAsDataURL(fileOrBlob);
                    URL.revokeObjectURL(objUrl);
                    return;
                }

                URL.revokeObjectURL(objUrl);
                setStatus("Imagem recebida!");
                setTriggerValue("picked", {
                    dataUrl: outDataUrl,
                    name: filename || "imagem.jpg",
                    source,
                    ts: Date.now(),
                });
            } catch (_err) {
                URL.revokeObjectURL(objUrl);
                setStatus("Não foi possível processar esta imagem.", true);
            }
        };
        img.onerror = () => {
            URL.revokeObjectURL(objUrl);
            setStatus("Arquivo de imagem inválido ou corrompido.", true);
        };
        img.src = objUrl;
    }

    function onZoneClick(e) {
        if (e.target === pickBtn || e.target === pasteBtn || e.target === fileInput) return;
        if (fileInput) fileInput.click();
    }

    function onPickClick(e) {
        e.stopPropagation();
        if (fileInput) fileInput.click();
    }

    function onFileChange() {
        const file = fileInput?.files?.[0];
        if (file) {
            encodeAndSend(file, file.name, "upload");
            fileInput.value = "";
        }
    }

    function onDragOver(e) {
        e.preventDefault();
        if (zone) zone.classList.add("is-dragover");
    }

    function onDragLeave(e) {
        if (e.target === zone) {
            zone.classList.remove("is-dragover");
        }
    }

    function onDrop(e) {
        e.preventDefault();
        if (zone) zone.classList.remove("is-dragover");
        const file = e.dataTransfer?.files?.[0];
        if (file) {
            encodeAndSend(file, file.name, "upload");
        }
    }

    function onDocPaste(event) {
        const active = document.activeElement;
        if (
            active &&
            (active.tagName === "INPUT" ||
                active.tagName === "TEXTAREA" ||
                active.isContentEditable)
        ) {
            return;
        }
        const items = (event.clipboardData || window.clipboardData)?.items;
        if (!items) return;
        for (const item of items) {
            if (item.type && item.type.startsWith("image/")) {
                event.preventDefault();
                encodeAndSend(item.getAsFile(), "imagem_colada.png", "paste");
                return;
            }
        }
    }

    async function onPasteClick(e) {
        e.stopPropagation();
        if (!navigator.clipboard || !navigator.clipboard.read) {
            setStatus("Use Ctrl+V diretamente na página.", true);
            return;
        }
        try {
            const clipboardItems = await navigator.clipboard.read();
            for (const item of clipboardItems) {
                const imgType = item.types.find((t) => t.startsWith("image/"));
                if (imgType) {
                    const blob = await item.getType(imgType);
                    encodeAndSend(blob, "imagem_colada.png", "paste");
                    return;
                }
            }
            setStatus("Nenhuma imagem encontrada na área de transferência.", true);
        } catch (_err) {
            setStatus("Permissão bloqueada — pressione Ctrl+V na página.", true);
        }
    }

    if (zone) {
        zone.addEventListener("click", onZoneClick);
        zone.addEventListener("dragover", onDragOver);
        zone.addEventListener("dragleave", onDragLeave);
        zone.addEventListener("drop", onDrop);
    }
    if (pickBtn) pickBtn.addEventListener("click", onPickClick);
    if (pasteBtn) pasteBtn.addEventListener("click", onPasteClick);
    if (fileInput) fileInput.addEventListener("change", onFileChange);
    document.addEventListener("paste", onDocPaste);

    return () => {
        if (zone) {
            zone.removeEventListener("click", onZoneClick);
            zone.removeEventListener("dragover", onDragOver);
            zone.removeEventListener("dragleave", onDragLeave);
            zone.removeEventListener("drop", onDrop);
        }
        if (pickBtn) pickBtn.removeEventListener("click", onPickClick);
        if (pasteBtn) pasteBtn.removeEventListener("click", onPasteClick);
        if (fileInput) fileInput.removeEventListener("change", onFileChange);
        document.removeEventListener("paste", onDocPaste);
    };
}
"""

_UNIFIED_INPUT_COMPONENT = None
if hasattr(st.components, "v2") and hasattr(st.components.v2, "component"):
    _UNIFIED_INPUT_COMPONENT = st.components.v2.component(
        "unified_image_input",
        html=_INPUT_HTML,
        css=_INPUT_CSS,
        js=_INPUT_JS,
    )


def render_unified_image_input() -> dict[str, Any] | None:
    """Renderiza a caixa unificada (Upload + Drag&Drop + Ctrl+V).

    Retorna dict {"bytes", "name", "source", "ts"} quando uma nova imagem é enviada/colada.
    """
    if _UNIFIED_INPUT_COMPONENT is None:
        return None

    result = _UNIFIED_INPUT_COMPONENT(on_picked_change=lambda: None)
    payload = getattr(result, "picked", None)
    if not isinstance(payload, dict):
        return None

    data_url = payload.get("dataUrl")
    ts = payload.get("ts")
    if not isinstance(data_url, str) or "," not in data_url or not isinstance(ts, (int, float)):
        return None

    try:
        _, b64_data = data_url.split(",", 1)
        raw_bytes = base64.b64decode(b64_data)
        if not raw_bytes:
            return None
        return {
            "bytes": raw_bytes,
            "name": str(payload.get("name") or "imagem.png"),
            "source": str(payload.get("source") or "upload"),
            "ts": int(ts),
        }
    except Exception:
        return None
