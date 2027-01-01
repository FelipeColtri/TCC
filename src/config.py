"""Constantes, metadados das arquiteturas, fichas agronômicas e dados do TCC."""

from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"
FIGURES_DIR = ASSETS_DIR / "figures"
SAMPLES_DIR = ASSETS_DIR / "samples"

GITHUB_REPO = "FelipeColtri/TCC"
GITHUB_URL = f"https://github.com/{GITHUB_REPO}"
RELEASE_TAG = "v1.0.0"
RELEASE_BASE_URL = f"{GITHUB_URL}/releases/download/{RELEASE_TAG}"
RELEASES_URL = f"{GITHUB_URL}/releases"
RELEASE_PAGE_URL = f"{GITHUB_URL}/releases/tag/{RELEASE_TAG}"
MONOGRAFIA_URL = f"{GITHUB_URL}/blob/main/Monografia.pdf"

IMG_SIZE = 224

# Ordem alfabética idêntica à gerada no treinamento (sorted(dir.iterdir()))
CLASS_NAMES: list[str] = ["Glomerella", "Herbicida", "Magnésio", "Potássio", "Sarna"]

SAMPLE_IMAGES: dict[str, Path] = {
    "Glomerella": SAMPLES_DIR / "glomerella.png",
    "Herbicida": SAMPLES_DIR / "herbicida.png",
    "Magnésio": SAMPLES_DIR / "magnesio.png",
    "Potássio": SAMPLES_DIR / "potassio.png",
    "Sarna": SAMPLES_DIR / "sarna.png",
}

CLASS_INFO: dict[str, dict[str, str | float | None]] = {
    "Glomerella": {
        "full_name": "Mancha Foliar de Glomerella",
        "category": "Doença Fúngica",
        "agent": "Complexo fúngico Colletotrichum spp.",
        "symptoms": (
            "Manchas avermelhadas iniciais sem margens definidas, evoluindo para coloração "
            "amarelo-acinzentada com pontuações escuras no centro em lesões mais antigas."
        ),
        "f1_mobilenet": 96.69,
        "color": "#D97706",
        "bg": "#FEF3C7",
        "overlap_note": None,
    },
    "Herbicida": {
        "full_name": "Dano por Herbicida (Fitotoxicidade)",
        "category": "Dano Abiótico",
        "agent": "Deriva ou aplicação inadequada de defensivos agrícolas",
        "symptoms": (
            "Padrões cloróticos e necróticos irregulares sobre o limbo foliar, que podem "
            "simular visualmente sintomas de doenças fúngicas em campo."
        ),
        "f1_mobilenet": 92.02,
        "color": "#7C3AED",
        "bg": "#EDE9FE",
        "overlap_note": None,
    },
    "Magnésio": {
        "full_name": "Deficiência de Magnésio (Mg)",
        "category": "Distúrbio Nutricional",
        "agent": "Déficit nutricional comprometendo a síntese de clorofila",
        "symptoms": (
            "Clorose internerval (amarelecimento progressivo entre as nervuras), "
            "manifestando-se principalmente nas folhas mais velhas."
        ),
        "f1_mobilenet": 83.48,
        "color": "#0284C7",
        "bg": "#E0F2FE",
        "overlap_note": (
            "Atenção clínica (Seção 5.3 da Monografia): as deficiências de Magnésio e "
            "Potássio compartilham forte sobreposição cromática devido à clorose foliar "
            "(amarelecimento nas bordas e nervuras). Recomenda-se comparar a probabilidade "
            "das duas classes e observar o mapa Grad-CAM."
        ),
    },
    "Potássio": {
        "full_name": "Deficiência de Potássio (K)",
        "category": "Distúrbio Nutricional",
        "agent": "Desequilíbrio nutricional com redução da eficiência fisiológica",
        "symptoms": (
            "Clorose e necrose marginal no limbo foliar, acompanhadas de menor resistência "
            "da planta a estresses bióticos e abióticos."
        ),
        "f1_mobilenet": 91.95,
        "color": "#EA580C",
        "bg": "#FFEDD5",
        "overlap_note": (
            "Atenção clínica (Seção 5.3 da Monografia): as deficiências de Potássio e "
            "Magnésio compartilham forte sobreposição cromática devido à clorose foliar "
            "(amarelecimento nas bordas e nervuras). Recomenda-se comparar a probabilidade "
            "das duas classes e observar o mapa Grad-CAM."
        ),
    },
    "Sarna": {
        "full_name": "Sarna da Macieira",
        "category": "Doença Fúngica",
        "agent": "Fungo Venturia inaequalis",
        "symptoms": (
            "Manchas circulares de cor verde-oliva que evoluem para aspecto aveludado "
            "escuro ou acinzentado, causando distorções estruturais em folhas jovens."
        ),
        "f1_mobilenet": 95.25,
        "color": "#15803D",
        "bg": "#DCFCE7",
        "overlap_note": None,
    },
}

# Ordenado do melhor desempenho global para a baseline clássica
MODEL_SPECS: dict[str, dict[str, str | int | float]] = {
    "MobileNetV3Large": {
        "filename": "MobileNetV3Large_best.keras",
        "gradcam_layer": "activation_19",
        "params": 3_490_949,
        "orig_size_mb": 39.22,
        "size_mb": 13.98,
        "tcc_acc": 93.36,
        "tcc_f1": 91.87,
        "tcc_prec": 91.26,
        "tcc_rec": 92.64,
        "fold_time_min": 33.65,
        "fold_std_min": 0.26,
        "total_time_min": 168.23,
        "badge": "🏆 Melhor Modelo (TCC)",
        "paradigm": "Mobile / NAS + SE",
        "summary": (
            "Convoluções separáveis em profundidade, blocos Squeeze-and-Excitation e "
            "ativação h-swish. Vencedora geral e ideal para Edge Computing."
        ),
    },
    "EfficientNetB0": {
        "filename": "EfficientNetB0_best.keras",
        "gradcam_layer": "top_activation",
        "params": 4_708_008,
        "orig_size_mb": 51.80,
        "size_mb": 18.77,
        "tcc_acc": 92.96,
        "tcc_f1": 91.59,
        "tcc_prec": 91.05,
        "tcc_rec": 92.29,
        "fold_time_min": 52.96,
        "fold_std_min": 0.28,
        "total_time_min": 264.78,
        "badge": "🥈 2º Lugar (Equivalente)",
        "paradigm": "Escalonamento Composto",
        "summary": (
            "Blocos MBConv com atenção SE descobertos via NAS. Estatisticamente equivalente "
            "à MobileNetV3Large e líder isolada em Magnésio (84,27%)."
        ),
    },
    "DenseNet121": {
        "filename": "DenseNet121_best.keras",
        "gradcam_layer": "relu",
        "params": 7_564_869,
        "orig_size_mb": 69.29,
        "size_mb": 30.30,
        "tcc_acc": 84.84,
        "tcc_f1": 82.45,
        "tcc_prec": 84.16,
        "tcc_rec": 83.21,
        "fold_time_min": 86.46,
        "fold_std_min": 0.51,
        "total_time_min": 432.28,
        "badge": "3º Lugar",
        "paradigm": "Conectividade Densa",
        "summary": (
            "Concatenação direta entre camadas precedentes, maximizando reuso de mapas "
            "de características e fluxo de gradiente."
        ),
    },
    "ResNet50": {
        "filename": "ResNet50_best.keras",
        "gradcam_layer": "conv5_block3_out",
        "params": 24_639_365,
        "orig_size_mb": 265.35,
        "size_mb": 94.62,
        "tcc_acc": 81.75,
        "tcc_f1": 79.37,
        "tcc_prec": 79.92,
        "tcc_rec": 79.98,
        "fold_time_min": 82.83,
        "fold_std_min": 0.70,
        "total_time_min": 414.15,
        "badge": "4º Lugar",
        "paradigm": "Conexões Residuais",
        "summary": (
            "Blocos residuais (skip connections) que mitigam o desaparecimento de gradiente "
            "em redes mais profundas."
        ),
    },
    "VGG16": {
        "filename": "VGG16_best.keras",
        "gradcam_layer": "block5_conv3",
        "params": 14_979_909,
        "orig_size_mb": 162.80,
        "size_mb": 57.24,
        "tcc_acc": 76.51,
        "tcc_f1": 73.18,
        "tcc_prec": 75.10,
        "tcc_rec": 74.66,
        "fold_time_min": 89.23,
        "fold_std_min": 1.49,
        "total_time_min": 446.14,
        "badge": "Baseline Clássica",
        "paradigm": "Sequencial Profunda",
        "summary": (
            "Arquitetura linear clássica com filtros convolucionais 3×3 empilhados. "
            "Utilizada como linha de base estrutural."
        ),
    },
}

# Tabela 2 da Monografia — F1-Score (%) por distúrbio foliar
TCC_F1_BY_CLASS: dict[str, dict[str, float]] = {
    "MobileNetV3Large": {
        "Glomerella": 96.69,
        "Herbicida": 92.02,
        "Magnésio": 83.48,
        "Potássio": 91.95,
        "Sarna": 95.25,
    },
    "EfficientNetB0": {
        "Glomerella": 96.21,
        "Herbicida": 91.36,
        "Magnésio": 84.27,
        "Potássio": 91.59,
        "Sarna": 94.55,
    },
    "DenseNet121": {
        "Glomerella": 89.54,
        "Herbicida": 78.48,
        "Magnésio": 73.62,
        "Potássio": 80.68,
        "Sarna": 89.95,
    },
    "ResNet50": {
        "Glomerella": 81.90,
        "Herbicida": 71.64,
        "Magnésio": 72.92,
        "Potássio": 81.17,
        "Sarna": 89.24,
    },
    "VGG16": {
        "Glomerella": 81.96,
        "Herbicida": 65.78,
        "Magnésio": 62.47,
        "Potássio": 70.37,
        "Sarna": 85.33,
    },
}

# Quadro 5 da Monografia — Distribuição original dos 32.384 fragmentos (patches)
DATASET_DISTRIBUTION: dict[str, int] = {
    "Sarna": 9902,
    "Glomerella": 9245,
    "Potássio": 5428,
    "Herbicida": 4507,
    "Magnésio": 3302,
}
