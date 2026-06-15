# Detecção e Classificação de Distúrbios em Folhas de Macieira usando Redes Neurais Convolucionais

Este repositório contém o código-fonte de um estudo empírico focado na aplicação de Visão Computacional para a agricultura de precisão. O projeto implementa um pipeline preditivo ponta a ponta para a classificação de doenças, deficiências nutricionais e danos por herbicidas em folhas de macieira.

## 🎯 Objetivo do Projeto
O objetivo principal é avaliar e comparar o desempenho, a capacidade de generalização e a eficiência computacional de cinco arquiteturas de Redes Neurais Convolucionais (CNNs) submetidas ao mesmo conjunto de dados e restrições de hardware. 

As arquiteturas avaliadas representam um espectro evolutivo de designs topológicos:
* **VGG16** (Baseline sequencial profundo)
* **ResNet50** (Conexões residuais)
* **DenseNet121** (Conectividade densa)
* **MobileNetV3Large** (Eficiência em dispositivos móveis via NAS)
* **EfficientNetB0** (Escalonamento composto ótimo)

## ⚙️ Arquitetura do Pipeline (Engenharia de Dados)
Para lidar com o alto volume de matrizes de imagens e evitar o esgotamento de memória (Out-Of-Memory) ou gargalos de I/O na GPU, o código implementa:
1. **Esteira ETL de Alto Desempenho:** Conversão das imagens brutas em binários `TFRecords`.
2. **Processamento Paralelo Asíncrono:** Uso do módulo `tf.data.AUTOTUNE` para leitura e pré-processamento via CPU, mantendo a GPU dedicada apenas a cálculos tensoriais.
3. **Data Augmentation Dinâmico:** Transformações morfológicas e de ruído processadas *on-the-fly* no grafo computacional da rede.
4. **Validação Rigorosa:** Separação inicial de 10% do conjunto de dados para Teste Cego (*Hold-out*), seguida de uma Validação Cruzada Estratificada (*5-Fold Cross-Validation*) no subconjunto de treinamento.
5. **Transfer Learning:** Inicialização com pesos da base `ImageNet`, dividida em fases de *Warm-up* (treinamento do topo classificador) e *Fine-Tuning* (descongelamento parcial da arquitetura base).

## 🚀 Como Executar
O pipeline foi desenvolvido e otimizado para o ambiente **Google Colaboratory**.
1. Faça o upload do arquivo `apple_leaf_disease_pipeline.ipynb` para o Google Colab.
2. Certifique-se de configurar o ambiente de execução para utilizar uma aceleradora gráfica (Hardware Accelerator: GPU).
3. Adapte as variáveis `DRIVE_DATASET` e `OUTPUT_ROOT` no bloco de configuração para refletirem a estrutura de diretórios do seu Google Drive.
4. Execute as células sequencialmente.

## 📊 Principais Saídas
Ao final da execução, o script consolida automaticamente a avaliação contra o conjunto de Teste Cego, gerando:
* Curvas de aprendizado (Loss/Accuracy) por época.
* Matrizes de Confusão para análise de falsos positivos/negativos.
* Gráfico de Radar comparando o F1-Score específico por classe de patologia.
* Arquivos CSV e `.tex` com os relatórios consolidados de métricas (Precision, Recall, F1-Score).
