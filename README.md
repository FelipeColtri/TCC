<div align="center">

# 🍎 Diagnóstico Foliar de Macieiras com CNNs & Grad-CAM

**Avaliação comparativa de 5 arquiteturas de Redes Neurais Convolucionais (VGG16, ResNet50, DenseNet121, MobileNetV3Large e EfficientNetB0) para agricultura de precisão — com pipeline ETL em TFRecords, validação estatística rigorosa e aplicação web interativa com Inteligência Artificial Explicável (Grad-CAM).**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x%20%2F%20Keras%203-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App%20Interativo-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Acurácia](https://img.shields.io/badge/Melhor%20Acur%C3%A1cia-93%2C36%25-1B6B4A)](#principais-resultados)
[![F1-Macro](https://img.shields.io/badge/F1--Score%20Macro-91%2C87%25-1B6B4A)](#principais-resultados)
[![UTFPR](https://img.shields.io/badge/TCC-UTFPR%20Pato%20Branco-FDB913)](Monografia.pdf)
[![Licença](https://img.shields.io/badge/Licen%C3%A7a-CC%20BY%204.0-lightgrey)](https://creativecommons.org/licenses/by/4.0/)

[📄 **Ler Monografia (PDF)**](Monografia.pdf) · [🚀 **Aplicação Streamlit**](#aplicacao-interativa-streamlit--grad-cam) · [📊 **Resultados**](#principais-resultados) · [📓 **Notebook de Treino**](TCC.ipynb) · [📦 **Releases (Pesos `.keras`)**](https://github.com/FelipeColtri/TCC/releases)

</div>

---

## 🎯 Visão Geral do Projeto

Doenças fúngicas, deficiências nutricionais e danos por herbicida causam perdas expressivas na pomicultura da maçã. Este Trabalho de Conclusão de Curso (Engenharia de Computação — UTFPR) investiga o equilíbrio entre **desempenho preditivo** e **viabilidade computacional** (*Edge Computing*) de cinco gerações de CNNs aplicadas a **32.384 fragmentos (*patches*) foliares de 224×224 px** em cinco classes: **Glomerella**, **Sarna**, **Herbicida**, **Magnésio** e **Potássio**.

> **Destaque principal:** arquiteturas móveis com atenção *Squeeze-and-Excitation* (**MobileNetV3Large** e **EfficientNetB0**) superaram redes clássicas densas em **até 16,8 pontos percentuais de acurácia**, com a **MobileNetV3Large** vencendo no desempate por eficiência: **33,65 min/fold** (**57,4% mais rápida** que a EfficientNetB0) e apenas **3,49 M de parâmetros** (~14 MB para inferência).

| Métrica do Estudo | Valor |
|---|---|
| Total de fragmentos analisados (*patches* 224×224) | **32.384** (5 classes) |
| Protocolo de validação | **Hold-out cego (10%) + 5-Fold CV Estratificado** |
| Melhor Acurácia Global (Ensemble 5-Fold) | **93,36%** (MobileNetV3Large) |
| Melhor F1-Score Macro | **91,87%** (MobileNetV3Large) |
| Acerto em doenças fúngicas (Glomerella / Sarna) | **96,69% / 95,25%** |
| Redução de peso dos modelos para produção | **588,5 MB → 214,9 MB (-63,5%, zero perda numérica)** |

---

## 🖥️ Preview da Aplicação Interativa

| Diagnóstico Interativo (`Grad-CAM Médio` + Abas por CNN) | Painel de Benchmark do TCC |
|:---:|:---:|
| ![Diagnóstico Interativo com Grad-CAM](assets/screenshots/app_diagnostico.png) | ![Painel de Benchmark do TCC](assets/screenshots/app_benchmark.png) |

<details>
<summary><b>🧭 Ver aba Metodologia &amp; Arquitetura (Fluxograma ponta a ponta)</b></summary>

<br>

![Metodologia e Fluxograma do Pipeline](assets/screenshots/app_metodologia.png)

</details>

---

## 📊 Principais Resultados

### Ranking Global no Conjunto de Teste Cego (Hold-out 10%)

| # | Arquitetura | Paradigma | Acurácia (%) | F1-Score Macro (%) | Precisão (%) | Recall (%) | Parâmetros | Peso Inferência |
|:-:|:---|:---|---:|---:|---:|---:|---:|---:|
| 🥇 | **MobileNetV3Large** | Mobile / NAS + SE | **93,36** | **91,87** | **91,26** | **92,64** | 3,49 M | **14,0 MB** |
| 🥈 | **EfficientNetB0** | Escalonamento Composto | 92,96 | 91,59 | 91,05 | 92,29 | 4,71 M | 18,8 MB |
| 🥉 | **DenseNet121** | Conectividade Densa | 84,84 | 82,45 | 84,16 | 83,21 | 7,56 M | 30,3 MB |
| 4º | **ResNet50** | Conexões Residuais | 81,75 | 79,37 | 79,92 | 79,98 | 24,64 M | 94,6 MB |
| 5º | **VGG16** | Sequencial Profunda | 76,51 | 73,18* | 75,10 | 74,66 | 14,98 M | 57,2 MB |

<sub>\*Média macro exata dos F1-Scores por classe da Tabela 2 e exibida na Figura 14 da monografia (`73,18%`).</sub>

### F1-Score (%) por Distúrbio Foliar

| Arquitetura | Glomerella | Herbicida | Magnésio | Potássio | Sarna |
|:---|---:|---:|---:|---:|---:|
| **MobileNetV3Large** | **96,69** | **92,02** | 83,48 | **91,95** | **95,25** |
| **EfficientNetB0** | 96,21 | 91,36 | **84,27** | 91,59 | 94,55 |
| DenseNet121 | 89,54 | 78,48 | 73,62 | 80,68 | 89,95 |
| ResNet50 | 81,90 | 71,64 | 72,92 | 81,17 | 89,24 |
| VGG16 | 81,96 | 65,78 | 62,47 | 70,37 | 85,33 |

### Custo Computacional de Treinamento (GPU NVIDIA L4 · 5 Folds)

| Arquitetura | Tempo Médio / Fold (min) | Desvio Padrão (min) | Tempo Total (min) |
|:---|---:|---:|---:|
| **MobileNetV3Large** | **33,65** | **0,26** | **168,23** |
| EfficientNetB0 | 52,96 | 0,28 | 264,78 |
| ResNet50 | 82,83 | 0,70 | 414,15 |
| DenseNet121 | 86,46 | 0,51 | 432,28 |
| VGG16 | 89,23 | 1,49 | 446,14 |

### Figuras da Monografia

| Comparativo de Arquiteturas (Fig. 14) | Radar de F1-Score por Classe (Fig. 15) |
|:---:|:---:|
| ![Comparativo de Arquiteturas](assets/figures/comparativo_arquiteturas.png) | ![Radar de F1-Score por Classe](assets/figures/radar_classes.png) |

| Matriz de Confusão — MobileNetV3Large (Fig. 16) | Matriz de Confusão — EfficientNetB0 (Fig. 17) |
|:---:|:---:|
| ![Matriz de Confusão MobileNetV3Large](assets/figures/matriz_mobilenetv3.png) | ![Matriz de Confusão EfficientNetB0](assets/figures/matriz_efficientnetb0.png) |

<details>
<summary><b>📈 Ver curvas de aprendizado (Fine-Tuning) — MobileNetV3Large e EfficientNetB0</b></summary>

<br>

**MobileNetV3Large (Fig. 18):**
![Curvas MobileNetV3Large](assets/figures/curvas_mobilenetv3.png)

**EfficientNetB0 (Fig. 19):**
![Curvas EfficientNetB0](assets/figures/curvas_efficientnetb0.png)

</details>

---

## ⚙️ Arquitetura do Pipeline (Engenharia de Dados & Modelagem)

```mermaid
flowchart LR
    A["Imagens Originais\nNachtigall (2016)"] --> B["Segmentação SAM\n+ Patches 224×224\n(32.384 amostras)"]
    B --> C["Hold-out Estratificado\n10% Teste Cego"]
    B --> D["5-Fold Cross-Validation\n(90% Treino/Val)"]
    D --> E["ETL TFRecords\n+ Random Undersampling\n+ tf.data.AUTOTUNE"]
    E --> F["Data Augmentation GPU\n(Flip, Rotation, Zoom,\nBrightness)"]
    F --> G["Transfer Learning 2 Fases\nWarm-up (20 ep) + Fine-Tuning (80 ep)\nNVIDIA L4"]
    G --> H["Ensemble Softmax Voting\n+ Avaliação no Teste Cego"]
    H --> I["App Streamlit\n+ XAI Grad-CAM"]
```

- **Esteira ETL de alto desempenho:** conversão das imagens em binários `TFRecords` contíguos, leitura/redimensionamento assíncrono na CPU (`/CPU:0` + `AUTOTUNE`) e GPU dedicada a cálculos tensoriais.
- **Balanceamento sem vazamento:** *Random Undersampling* aplicado apenas na criação dos `TFRecords` de treinamento de cada *fold*, preservando o desbalanceamento real na validação e no teste cego.
- **Transfer Learning padronizado:** cabeça classificadora idêntica para todas as 5 redes (`GAP → Dense(512, ReLU, L2=1e-4) → Dropout(0.5) → Softmax(5)`), isolando a arquitetura como única variável independente.
- **Inteligência Artificial Explicável (Grad-CAM):** extensão implementada no app web (principal recomendação de trabalhos futuros do Capítulo 6 da monografia), utilizando logits pré-Softmax para evitar saturação de gradiente mesmo em predições com ~100% de confiança.

---

## 🚀 Aplicação Interativa (Streamlit + Grad-CAM)

A interface web em [app.py](app.py) reúne:
- **Entrada unificada:** envio por clique, arrastar e soltar ou `Ctrl+V` em um único campo, além de **5 amostras reais** da monografia.
- **Recorte interativo 1:1:** enquadramento arrastável e redimensionável sobre fotos externas de folha inteira, executando inferência apenas sob confirmação.
- **Resumo do Consenso + Grad-CAM Médio:** visão agregada (*Softmax Voting*) com mapa de atenção consensual, KPIs e ficha agronômica do distúrbio.
- **Inspeção por Arquitetura (abas instantâneas):** predição, confiança, margem 1ª vs 2ª classe, latência em CPU, Grad-CAM individual e distribuição completa de probabilidades para cada uma das 5 CNNs.
- **Comparativo & Dashboard do TCC:** gráfico agrupado, tabela consolidada, fronteira de eficiência (*F1-Macro × Tempo/Fold*), fluxograma SVG do pipeline e galeria original da monografia.

### Como executar localmente

```bash
# 1. Clone o repositório
git clone https://github.com/FelipeColtri/TCC.git
cd TCC

# 2. Crie e ative o ambiente virtual
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows

# 3. Instale as dependências
pip install -r requirements.txt

# 4. Inicie a aplicação
streamlit run app.py
```

> **Sobre os pesos `.keras`:** para manter o repositório leve e rápido para clonar, os 5 modelos otimizados (~215 MB no total, sem estado do otimizador Adam) serão distribuídos via [**GitHub Releases**](https://github.com/FelipeColtri/TCC/releases) (tag `v1.0.0`). Quando publicados na Release, o próprio `app.py` baixa automaticamente apenas os modelos selecionados (com barra de progresso e cache local em `models/`).

### Como reproduzir o treinamento (`TCC.ipynb`)

1. Abra [TCC.ipynb](TCC.ipynb) no **Google Colaboratory**.
2. Configure o ambiente de execução para **GPU** (recomendado: T4, V100 ou L4).
3. Ajuste os caminhos `drive_path`, `TFRECORD_ROOT` e `OUTPUT_ROOT` para a estrutura do seu Google Drive.
4. Execute as células sequencialmente para gerar os `TFRecords`, treinar os 5 *folds* das 5 arquiteturas e exportar gráficos, CSVs e tabelas `.tex`.

---

## 📁 Estrutura do Repositório

```text
TCC/
├── app.py                        # Interface Streamlit (Diagnóstico, Benchmark e Metodologia)
├── TCC.ipynb                     # Notebook completo de ETL, treino 5-Fold e avaliação (Colab)
├── Monografia.pdf                # Trabalho de Conclusão de Curso completo (UTFPR, 2026)
├── requirements.txt              # Dependências portáveis da aplicação
├── .streamlit/
│   └── config.toml               # Tema visual customizado do Streamlit
├── src/
│   ├── config.py                 # Metadados das arquiteturas, fichas agronômicas e métricas
│   ├── inference.py              # Download via Release, pré-processamento específico e Grad-CAM
│   ├── image_input_component.py  # Entrada unificada (Upload, Drag & Drop e Ctrl+V)
│   └── cropper_component.py      # Recorte quadrado interativo diretamente sobre a imagem
├── scripts/
│   └── optimize_models.py        # Script que remove o estado Adam (-63,5% de tamanho)
├── assets/
│   ├── figures/                  # Figuras de resultados extraídas da monografia
│   ├── samples/                  # 5 patches reais (224×224) para teste com 1 clique
│   └── screenshots/              # Capturas reais da aplicação Streamlit
└── models/                       # Pasta de destino dos pesos .keras (ignorados no Git)
```

---

## 🔭 Trabalhos Futuros

- **Inferência em mosaico (*Tiled-Inference*):** processamento em tempo real de fotografias de folhas inteiras em alta resolução.
- **Quantização e *Edge Computing*:** conversão para TensorFlow Lite e medição empírica de latência/energia em dispositivos móveis.
- **Classificação multirrótulo (*Multi-label*):** detecção simultânea de múltiplos distúrbios na mesma lâmina foliar.
- **Espaços de cor alternativos (HSV / CIELAB):** investigação para reduzir a sobreposição cromática entre deficiências de Magnésio e Potássio.

---

## 👤 Autor & Referência

- **Autor:** Felipe José Aleixo Coltri — Bacharelado em Engenharia de Computação, **UTFPR Campus Pato Branco** (2026)
- **Orientadora:** Profª. Drª. Rúbia Eliza de Oliveira Schultz Ascari
- **GitHub:** [@FelipeColtri](https://github.com/FelipeColtri)
- **Dataset de origem:** Nachtigall (2016) / segmentação em *patches* por Romann (2025)

```bibtex
@misc{coltri2026tcc,
  author       = {Coltri, Felipe Jos{\'e} Aleixo},
  title        = {Avalia{\c{c}}{\~a}o Comparativa de Arquiteturas de Redes Neurais Convolucionais na Detec{\c{c}}{\~a}o e Classifica{\c{c}}{\~a}o de Dist{\'u}rbios em Folhas de Macieira},
  year         = {2026},
  school       = {Universidade Tecnol{\'o}gica Federal do Paran{\'a} (UTFPR), Campus Pato Branco},
  howpublished = {\url{https://github.com/FelipeColtri/TCC}}
}
```
