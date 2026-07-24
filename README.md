# SmartGrids DAS

Este repositório reúne experimentos com dados de *Distributed Acoustic Sensing* (DAS) offshore. A ideia central é estudar duas melhorias práticas para lidar com dados DAS de grande volume: compactação aprendida dos sinais e filtragem leve de falsos positivos em candidatos a eventos.

O projeto foi motivado pelo cenário do estudo “Multiplexed Distributed Acoustic Sensing offshore Central Oregon”, que mostra o uso de DAS multiplexado em cabo submarino. Este repositório não tenta reproduzir toda a cadeia científica desse estudo. Em vez disso, implementa componentes experimentais menores, reprodutíveis e fáceis de avaliar separadamente.

## O Que Este Projeto Faz

O repositório tem duas frentes principais.

1. **Compactação de dados DAS com VQ-VAE**

   Dados HDF5 brutos são convertidos em blocos `[canal, tempo]`. Um VQ-VAE convolucional aprende a representar esses blocos por códigos discretos compactos e depois reconstruí-los.

   Fluxo resumido:

   ```text
   HDF5 bruto -> blocos [canal, tempo] -> VQ-VAE -> códigos discretos -> reconstrução
   ```

2. **Filtro leve de falsos positivos**

   Um pipeline de pós-processamento gera candidatos a eventos em recortes DAS, extrai características simples e treina classificadores leves para rejeitar candidatos provavelmente falsos.

   Fluxo resumido:

   ```text
   recortes DAS -> candidatos -> features -> rótulos fracos -> classificador -> candidatos filtrados
   ```

Também existe um experimento integrado que aplica classificadores treinados em dados brutos sobre recortes reconstruídos pelo VQ-VAE. Esse teste ajuda a verificar se a compactação preserva informação suficiente para tarefas downstream.

## Resultados Atuais

### VQ-VAE

Avaliação registrada em `runs/vqvae_eval/results/summary.json`:

| Métrica | Valor |
|---|---:|
| Amostras avaliadas | 2442 |
| Razão de compressão estimada | 744,73 |
| SNR médio | 9,09 dB |
| PSNR médio | 27,47 dB |
| Correlação média | 0,9017 |
| RMSE médio denormalizado | 0,3386 |
| MAE médio denormalizado | 0,2441 |
| Códigos únicos globais | 1141 / 2048 |

Esses números indicam boa compactação e reconstrução global, mas não garantem que todos os detalhes relevantes para análise sismológica sejam preservados.

### Filtro De Falsos Positivos

Avaliação registrada em `runs/false_positive_filter/model_random_forest/summary.json`:

| Item | Valor |
|---|---:|
| Candidatos gerados | 932 |
| Rótulos positivos | 32 |
| Rótulos negativos | 458 |
| Rótulos ignorados | 442 |
| Linhas supervisionadas usadas | 490 |
| Holdout positivo | 10 |
| Holdout negativo | 92 |
| F1 dos candidatos brutos no holdout | 0,1786 |
| F1 do `random_forest` no holdout | 1,0000 |
| Falsos positivos por hora no holdout | 0,00 |

Esse resultado deve ser lido com cautela: os rótulos são fracos e parcialmente derivados por revisão automática. Ele é útil como experimento preliminar de pós-processamento, não como validação operacional completa.

### Classificação Em Dados Reconstruídos

Avaliação registrada em `runs/false_positive_filter/vqvae_reconstruction/reconstruction_summary.json`:

| Métrica | Valor |
|---|---:|
| Recortes reconstruídos | 32 |
| Correlação média | 0,3585 |
| SNR médio | -1,01 dB |
| RMSE relativo médio | 1,1256 |
| Razão de compressão média | 696,56 |

Quando os classificadores treinados em features dos dados brutos foram avaliados sobre reconstruções do VQ-VAE, o melhor F1 caiu para aproximadamente 0,3019. Isso mostra que a compactação atual é promissora para armazenamento/representação, mas ainda não deve ser assumida como transparente para tarefas de detecção.

## Estrutura Útil Do Repositório

```text
.
├── data/                 # Download e preparação de dados HDF5 para treino/teste
├── detection/            # Geração de candidatos, rotulagem fraca e classificadores leves
├── vqvae/                # Treino, avaliação e reconstrução com VQ-VAE
├── requirements.txt      # Dependências Python
├── training_data/        # Dados locais gerados ou baixados, ignorados pelo git
└── runs/                 # Métricas, modelos e saídas experimentais, ignorados pelo git
```

Arquivos grandes e resultados locais, como HDF5, checkpoints `.pt`, arrays `.npy`/`.npz` e CSVs massivos, normalmente ficam em `training_data/` ou `runs/` e não são versionados.

## Ambiente

Crie e ative um ambiente virtual:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Dependências principais:

```text
h5py
numpy
scikit-learn
torch
tqdm
xgboost
```

## Dados

Os scripts trabalham com arquivos HDF5 de DAS no formato geral:

```text
[tempo, canal]
```

Durante a preparação, os dados são convertidos para amostras no formato usado pelos modelos:

```text
[canal, tempo]
```

O caminho local padrão para dados brutos é:

```text
training_data/raw_data/{data}/{arquivo}.hdf5
```

O projeto usa GB decimal ao controlar tamanho de download/processamento:

```text
1 GB = 1.000.000.000 bytes
```

## Fluxo 1: Compactação Com VQ-VAE

### 1. Baixar Arquivos Brutos

```bash
.venv/bin/python data/download_training_data.py --gb 20 --workers 4
```

Opções úteis:

```bash
--gb 20
--workers 4
--dates 20240507 20240508
--seed 2024
--flat
```

Saída típica:

```text
training_data/raw_data/
training_data/download_manifest.csv
```

### 2. Preparar Amostras De Treino

```bash
.venv/bin/python data/prepare_training_data.py \
  --processed-gb 20 \
  --raw-dir training_data/raw_data \
  --output-dir training_data \
  --channels-per-sample 256 \
  --samples-per-file 4 \
  --output-format npy \
  --dtype float32 \
  --normalization none
```

Saída típica:

```text
training_data/processed_samples/
training_data/processed_manifest.csv
```

### 3. Treinar O VQ-VAE

```bash
.venv/bin/python vqvae/train_vqvae.py \
  --samples-dir training_data/processed_samples \
  --output-dir runs/vqvae \
  --epochs 20 \
  --batch-size 8 \
  --base-channels 64 \
  --embedding-dim 128 \
  --num-embeddings 2048 \
  --downsample-levels 4 \
  --normalize per-sample
```

Saída típica:

```text
runs/vqvae/best.pt
runs/vqvae/last.pt
runs/vqvae/metrics.csv
runs/vqvae/config.json
```

### 4. Preparar Holdout De Teste

```bash
.venv/bin/python data/prepare_test_data.py \
  --raw-dir training_data/raw_data \
  --train-manifest training_data/processed_manifest.csv \
  --output-dir training_data/processed_samples_test \
  --manifest-out training_data/processed_manifest_test.csv \
  --num-samples 2000 \
  --channels-per-sample 512 \
  --output-format npy \
  --dtype float32 \
  --normalization none
```

### 5. Avaliar Um Checkpoint

```bash
.venv/bin/python vqvae/evaluate_vqvae.py \
  --checkpoint runs/vqvae_512ch/best.pt \
  --samples-dir training_data/processed_samples_test \
  --output-dir runs/vqvae_eval \
  --device cuda \
  --save-images 16
```

Se não houver GPU disponível, use:

```bash
--device cpu
```

Saída típica:

```text
runs/vqvae_eval/results/summary.json
runs/vqvae_eval/results/per_sample_metrics.csv
runs/vqvae_eval/results/images/
```

## Fluxo 2: Filtro Leve De Falsos Positivos

O pipeline de detecção fica em `detection/` e pode ser executado por `make`.

### Gerar Base Rotulada Fraca

```bash
make -C detection pipeline
```

Esse alvo executa as etapas de:

1. construir janelas de busca para eventos conhecidos;
2. baixar arquivos HDF5 necessários;
3. extrair recortes centrados nesses eventos;
4. gerar catálogo permissivo de candidatos;
5. associar candidatos a eventos de referência;
6. aplicar revisão automática;
7. exportar `training_labels.csv`.

Saídas típicas:

```text
runs/false_positive_filter/labels/candidate_catalog.csv
runs/false_positive_filter/labels/candidate_catalog_labeled.csv
runs/false_positive_filter/labels/candidate_catalog_auto_review.csv
runs/false_positive_filter/labels/training_labels.csv
```

### Treinar O Classificador Padrão

```bash
make -C detection train
```

Por padrão, esse alvo treina um `random_forest` em:

```text
runs/false_positive_filter/model/
```

### Treinar Um Modelo Específico

```bash
.venv/bin/python detection/cli/train_false_positive_filter.py \
  --features-csv runs/false_positive_filter/labels/training_labels.csv \
  --output-dir runs/false_positive_filter/model_random_forest \
  --model-type random_forest
```

Modelos disponíveis no estado atual:

```text
logistic_regression
random_forest
gradient_boosting
xgboosting
```

## Fluxo 3: Reconstruir Recortes Com VQ-VAE

Este fluxo usa um checkpoint de VQ-VAE para reconstruir recortes de eventos e medir se a reconstrução preserva sinais úteis para o classificador.

```bash
.venv/bin/python vqvae/reconstruct_samples.py \
  --checkpoint runs/vqvae_512ch/best.pt \
  --manifest runs/false_positive_filter/labels/table1_event_samples_manifest.csv \
  --output-dir runs/false_positive_filter/vqvae_reconstruction/table1_event_samples \
  --manifest-out runs/false_positive_filter/vqvae_reconstruction/table1_event_samples_manifest.csv \
  --summary-json runs/false_positive_filter/vqvae_reconstruction/reconstruction_summary.json \
  --device cuda
```

Depois, as features podem ser recalculadas nos recortes reconstruídos e avaliadas com os modelos já treinados:

```bash
.venv/bin/python detection/cli/extract_fixed_candidate_features.py \
  --candidate-csv runs/false_positive_filter/labels/training_labels.csv \
  --manifest runs/false_positive_filter/vqvae_reconstruction/table1_event_samples_manifest.csv \
  --output-csv runs/false_positive_filter/vqvae_reconstruction/training_labels_reconstructed_features.csv
```

```bash
.venv/bin/python detection/cli/evaluate_false_positive_filter.py \
  --model-dir runs/false_positive_filter/model_random_forest \
  --features-csv runs/false_positive_filter/vqvae_reconstruction/training_labels_reconstructed_features.csv \
  --output-dir runs/false_positive_filter/vqvae_reconstruction/eval_random_forest
```

## Interpretação Correta Dos Experimentos

Este projeto deve ser lido como uma infraestrutura experimental, não como um sistema operacional completo de monitoramento sísmico.

Pontos importantes:

1. o VQ-VAE mede compactação e reconstrução, não qualidade sismológica final;
2. o filtro de falsos positivos usa rótulos fracos e revisão automática;
3. os classificadores leves não substituem inspeção manual nem pipelines completos de detecção;
4. métricas perfeitas em holdout pequeno devem ser interpretadas com cautela;
5. o experimento com dados reconstruídos mostra que alta compressão pode degradar tarefas downstream.

## Dicas De Uso

Para testar rapidamente se o ambiente está funcional, comece por comandos que apenas leem resultados existentes ou treinam modelos leves. Treinar o VQ-VAE é a etapa mais custosa.

Para evitar misturar experimentos incompatíveis, use diretórios de saída diferentes quando mudar parâmetros importantes, como número de canais, normalização, formato de amostra ou checkpoint.

Antes de versionar arquivos, verifique se não está incluindo dados grandes ou artefatos locais:

```bash
git status --short
```
