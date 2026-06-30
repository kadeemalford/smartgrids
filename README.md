# Experimentos de Compressao DAS com VQ-VAE

Este repositorio investiga compressao aprendida para dados de Distributed Acoustic Sensing (DAS) do experimento multiplexado OOI RCA 2024.

O foco atual e um pipeline simples e reproduzivel para:

1. baixar arquivos HDF5 brutos do experimento;
2. extrair amostras canal-tempo processadas;
3. treinar um VQ-VAE convolucional 2D;
4. criar um conjunto holdout de teste sem sobreposicao com treino;
5. avaliar checkpoints e salvar metricas e reconstrucoes.

Em termos práticos:

```text
arquivos HDF5 brutos -> samples [canal, tempo] -> VQ-VAE -> codigos discretos -> reconstrucao
```

## Contexto

O volume de dados DAS e um gargalo importante, especialmente em aquisicoes continuas. Este repositorio explora compressao com perda orientada por reconstrucao, com o objetivo de reduzir custo de armazenamento e transmissao sem perder informacao demais para uso posterior.

O projeto foi motivado por trabalhos sobre DAS offshore multiplexado e por abordagens recentes de reconstrucao/compressao de wavefields. Aqui, o caminho atual e um VQ-VAE com codebook discreto, pensado como base para compressao e possiveis tarefas futuras de analise orientada a eventos.

## Estrutura Do Repositorio

```text
.
├── bibliography/                         # Artigos e materiais suplementares
├── download_training_data.py             # Baixa arquivos DAS .hdf5 brutos
├── prepare_training_data.py              # Gera samples processados para treino
├── prepare_test_data.py                  # Gera samples holdout sem sobreposicao com treino
├── train_vqvae.py                        # Treina um VQ-VAE CNN 2D
├── evaluate_vqvae.py                     # Avalia checkpoint e salva metricas/reconstrucoes
├── ooi24_data_example_and_cable_info.ipynb
├── requirements.txt
├── training_data/                        # Saida local ignorada pelo git
└── runs/                                 # Checkpoints e metricas locais ignorados pelo git
```

Arquivos e diretorios gerados localmente, como `training_data/`, `runs/`, `.pt`, `.npy`, `.npz` e `.csv`, sao ignorados pelo git.

## Ambiente

Crie e ative um ambiente virtual:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Dependencias atuais:

```text
h5py
numpy
torch
tqdm
```

## Dados

Os dados OOI DAS 2024 sao acessados no formato:

```text
http://piweb.ooirsn.uw.edu/das24/data/{date}/dphi/{arquivo}.hdf5
```

Exemplo:

```text
http://piweb.ooirsn.uw.edu/das24/data/20240508/dphi/000005.hdf5
```

Os scripts deste repositorio assumem os dias atualmente suportados em `DEFAULT_WINDOWS`:

```text
20240506
20240507
20240508
20240509
20240510
```

Cada arquivo bruto contem um dataset 2D em `data`, com formato geral:

```text
[tempo, canal]
```

O pipeline de pre-processamento converte isso para samples no formato:

```text
[canal, tempo]
```

Observacao sobre unidade de tamanho: os scripts usam GB decimal.

```text
1 GB = 1.000.000.000 bytes
```

Para comparar com tamanhos reportados pelo sistema, prefira:

```bash
du -sh --si training_data/raw_data/
```

## Fluxo De Trabalho

### 1. Baixar Arquivos Brutos

Baixe um subconjunto distribuido no tempo:

```bash
.venv/bin/python download_training_data.py --gb 20 --workers 4
```

Por padrao, os arquivos vao para:

```text
training_data/raw_data/{date}/{HHMMSS}.hdf5
```

Opcoes uteis:

```bash
--gb 20
--workers 4
--dates 20240507 20240508
--seed 2024
--flat
```

Comportamento relevante:

1. o script para quando a pasta de destino atinge o tamanho alvo;
2. arquivos ja existentes sao pulados;
3. um manifesto de download e escrito em `training_data/download_manifest.csv`.

### 2. Gerar Samples De Treino

Extraia blocos canal-tempo a partir dos HDF5 locais:

```bash
.venv/bin/python prepare_training_data.py \
  --processed-gb 20 \
  --raw-dir training_data/raw_data \
  --output-dir training_data \
  --channels-per-sample 256 \
  --samples-per-file 4 \
  --output-format npy \
  --dtype float32 \
  --normalization none
```

Saidas principais:

```text
training_data/processed_samples/sample_00000000.npy
training_data/processed_manifest.csv
```

Cada sample salvo tem shape:

```text
[channels, time]
```

Parametros importantes:

```text
--channels-per-sample   largura do bloco de canais contiguos
--samples-per-file      quantos blocos extrair de cada HDF5
--channel-sampling      random ou even
--output-format         npy ou npz
--dtype                 float32 ou float16
--normalization         none, global-standard ou channel-standard
```

Comportamento relevante:

1. o script continua a partir do proximo `sample_id` se a pasta ja existir;
2. o manifesto registra arquivo bruto de origem, intervalo de canais e metadados basicos;
3. se voce mudar formato, normalizacao ou geometria das amostras, evite misturar saidas antigas e novas no mesmo diretorio.

### 3. Treinar O VQ-VAE

Treine o modelo com os samples processados:

```bash
.venv/bin/python train_vqvae.py \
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

Principais argumentos de treino:

```text
--recon-loss            mse, l1 ou mse_l1
--normalize             none, per-sample ou per-channel
--crop-time             crop temporal aleatorio opcional
--amp                   mixed precision em CUDA
--grad-accum-steps      acumulacao de gradiente
--resume                retoma de um checkpoint existente
--checkpoint-every      salva checkpoint intra-epoca
```

Saidas tipicas:

```text
runs/vqvae/
├── best.pt
├── last.pt
├── metrics.csv
├── config.json
├── epoch_005.pt
├── in_progress.pt
└── interrupted.pt
```

Comportamento relevante:

1. o split treino/validacao e aleatorio, controlado por `--val-fraction` e `--seed`;
2. o treino usa early stopping fixo no codigo;
3. `best.pt` guarda o melhor modelo segundo `val_loss`;
4. `last.pt` guarda o estado mais recente;
5. `--resume` restaura modelo e otimizador e continua do proximo epoch.

Se houver limitacao de memoria de GPU, as alavancas mais diretas sao:

```bash
--batch-size 1
--base-channels 32
--amp
--grad-accum-steps 2
--crop-time 1024
```

### 4. Gerar Samples Holdout De Teste

Depois de gerar o conjunto de treino, crie um conjunto de teste sem reutilizar os mesmos arquivos brutos:

```bash
.venv/bin/python prepare_test_data.py \
  --processed-gb 5 \
  --raw-dir training_data/raw_data \
  --output-dir training_data \
  --channels-per-sample 256 \
  --samples-per-file 4 \
  --output-format npy \
  --dtype float32 \
  --normalization none
```

Saidas principais:

```text
training_data/processed_samples_test/sample_00000000.npy
training_data/processed_manifest_test.csv
```

Regra central desse script:

1. ele le `training_data/processed_manifest.csv`;
2. exclui qualquer `date/source_filename` ja usado no treino;
3. tambem evita reutilizar arquivos brutos ja consumidos por testes anteriores.

Ou seja, o holdout e no nivel de arquivo HDF5 bruto, nao apenas no nivel de blocos de canais.

### 5. Avaliar Um Checkpoint

Avalie um checkpoint treinado em samples de validacao ou de teste:

```bash
.venv/bin/python evaluate_vqvae.py \
  --checkpoint runs/vqvae/best.pt \
  --samples-dir training_data/processed_samples_test \
  --output-dir runs/vqvae_eval \
  --device cuda \
  --save-images 16
```

Saidas tipicas:

```text
runs/vqvae_eval/
└── results/
    ├── per_sample_metrics.csv
    ├── summary.json
    └── images/
        ├── sample_0000_raw.pgm
        ├── sample_0000_recon.pgm
        ├── sample_0000_error.pgm
        └── sample_0000_arrays.npz
```

O script reutiliza a configuracao principal do checkpoint quando apropriado, especialmente `normalize` e `crop_time`, e ativa autocast em CUDA quando o checkpoint foi treinado com AMP.

Arquivos gerados:

1. `summary.json`: medias agregadas da avaliacao;
2. `per_sample_metrics.csv`: metricas por sample;
3. `images/*.pgm`: visualizacao simples de `raw`, `recon` e `error`;
4. `images/*_arrays.npz`: arrays numericos correspondentes.

## Modelo Atual

O modelo implementado em `train_vqvae.py` e um VQ-VAE convolucional 2D:

```text
entrada -> encoder CNN -> quantizador vetorial -> decoder CNN -> reconstrucao
```

Parametros estruturais principais:

```text
--base-channels
--embedding-dim
--num-embeddings
--downsample-levels
--commitment-cost
```

O modelo recebe tensores com shape:

```text
[B, 1, channels, time]
```

Se `channels` ou `time` nao forem multiplos de `2 ** downsample_levels`, o codigo faz padding automatico antes do encoder e recorta a saida no decoder.

## Metricas

As metricas de treino e avaliacao atualmente incluem:

```text
loss
recon_loss
vq_loss
mse
mae
snr_db
psnr_db
perplexity
code_usage
compression_ratio
```

Interpretacao rapida:

1. `snr_db` e `psnr_db` ajudam a medir fidelidade de reconstrucao;
2. `perplexity` e `code_usage` ajudam a detectar colapso do codebook;
3. `compression_ratio` e uma estimativa baseada no numero de indices latentes e em `--input-bits`.

## Decisoes Atuais De Projeto

As decisoes mais importantes refletidas no codigo hoje sao:

1. amostras sao blocos contiguos de canais, preservando estrutura espacial local;
2. o conjunto de teste e separado por arquivo bruto inteiro;
3. a avaliacao salva artefatos simples em PGM/NPZ, sem depender de bibliotecas extras de visualizacao;
4. o pipeline de pre-processamento evita transformacoes especificas de evento ou rotulagem;
5. o treinamento prioriza reconstrucao e compressao, nao deteccao downstream.

## Estado Atual Do Escopo

Atualmente o repositorio implementa:

```text
download de HDF5 brutos
geracao de samples processados de treino
geracao de samples holdout de teste
treino de VQ-VAE com checkpoints
avaliacao com metricas e reconstrucoes salvas em disco
```

Ainda nao implementa, de forma completa:

```text
exportacao final de um formato comprimido pronto para producao
medidas espectrais por banda
avaliacao downstream sismologica/event-aware
rotulagem automatica de eventos
treinamento multi-tarefa ou classificacao
```

## Observacoes Praticas

1. `prepare_training_data.py` e `prepare_test_data.py` podem reutilizar arquivos HDF5 ja baixados localmente;
2. `prepare_test_data.py` depende do manifesto de treino para garantir separacao holdout;
3. `evaluate_vqvae.py` pode ser usado tanto em `processed_samples_test` quanto em qualquer outro diretorio de samples compativel;
4. se voce alterar a convenção de dataset HDF5, caminhos ou formatos de sample, vale revisar os defaults documentados aqui e nos argumentos de cada script.
