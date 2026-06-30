# Experimentos de Compressao DAS com VQ-VAE

Este repositorio investiga compressao aprendida para dados de Distributed Acoustic Sensing (DAS) offshore do experimento multiplexado OOI RCA de 2024.

O objetivo inicial e treinar um Vector-Quantized Variational Autoencoder (VQ-VAE) em blocos canal-tempo de DAS. A ideia e representar os dados brutos por indices latentes discretos, reduzindo custo de armazenamento/transmissao e mantendo informacao suficiente para reconstruir o campo de ondas com perda aceitavel.

```text
arquivos DAS HDF5 -> blocos canal-tempo -> VQ-VAE -> indices discretos -> reconstrucao
```

No longo prazo, a mesma representacao comprimida pode ser usada tambem para deteccao/classificacao de eventos sismicos ou acusticos.

## Contexto Cientifico

O artigo-alvo e *Multiplexed Distributed Acoustic Sensing Offshore Central Oregon*. Ele mostra que DAS pode operar em fibra submarina ativa, multiplexado com telecomunicacoes, sem degradar a comunicacao.

Um gargalo importante que permanece e o volume de dados. O experimento de 2024 gerou centenas de GB por dia para um unico cabo. Este repositorio ataca esse problema pelo pre-processamento/compressao dos dados DAS.

O projeto tambem foi motivado pelo artigo de Ni et al. 2024, *Wavefield Reconstruction of Distributed Acoustic Sensing: Lossy Compression, Wavefield Separation, and Edge Computing*. Esse artigo usa SHRED/INR para reconstrucao e compressao, mas SHRED tende a reconstruir melhor baixas frequencias e pode perder transientes de alta frequencia. O VQ-VAE e explorado aqui como alternativa discreta, potencialmente mais adequada para codificacao e futura deteccao orientada a eventos.

## Estrutura Do Repositorio

```text
.
├── bibliography/                         # Artigos e materiais suplementares
├── download_training_data.py             # Baixa arquivos DAS .hdf5 brutos
├── prepare_training_data.py              # Extrai samples de treino dos .hdf5 locais
├── prepare_test_data.py                  # Extrai samples holdout sem sobreposicao com treino
├── train_vqvae.py                        # Treina um VQ-VAE CNN nos samples processados
├── evaluate_vqvae.py                     # Avalia checkpoint em samples holdout e salva reconstrucoes
├── ooi24_data_example_and_cable_info.ipynb
├── requirements.txt
└── training_data/                        # Ignorado pelo git
    ├── raw_data/                         # .hdf5 brutos baixados
    ├── processed_samples/                # samples .npy/.npz para treino
    ├── processed_samples_test/           # samples holdout .npy/.npz para teste
    ├── processed_manifest.csv            # manifesto dos samples de treino
    └── processed_manifest_test.csv       # manifesto dos samples de teste
```

O diretorio `training_data/`, os checkpoints e as metricas geradas sao ignorados pelo git.

## Ambiente

Crie e ative um ambiente virtual local:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Dependencias principais:

```text
h5py
numpy
```

## Fonte Dos Dados

Os dados OOI DAS 2024 estao disponiveis em:

```text
http://piweb.ooirsn.uw.edu/das24/data/{data}/dphi/{arquivo}.hdf5
```

Exemplo:

```text
http://piweb.ooirsn.uw.edu/das24/data/20240508/dphi/000005.hdf5
```

Cada arquivo bruto contem cerca de 10 segundos de dados DAS. Um arquivo representativo tem:

```text
dataset: /data
shape:   (2000, 15000)
dtype:   float32
eixo 0:  tempo
eixo 1:  canal
```

Como a taxa de amostragem e `200 Hz`, os `2000` pontos temporais correspondem a aproximadamente `10 s`.

Observacao sobre unidade de tamanho: os scripts usam GB decimal, isto e:

```text
1 GB = 1.000.000.000 bytes
```

O comando `du -sh` do Linux normalmente mostra GiB, embora use a letra `G`. Para comparar com os scripts, use:

```bash
du -sh --si training_data/raw_data/
```

## Fluxo De Trabalho

### 1. Baixar Arquivos HDF5 Brutos

Baixe um subconjunto aleatorio e distribuido no tempo:

```bash
.venv/bin/python download_training_data.py --gb 100 --workers 4
```

Por padrao, os arquivos sao salvos em:

```text
training_data/raw_data/{data}/{HHMMSS}.hdf5
```

Opcoes uteis:

```bash
--gb 100                  # tamanho alvo de dados brutos, em GB decimal
--workers 4               # downloads paralelos
--dates 20240507 20240508 # restringe datas
--seed 2024               # ordem aleatoria reprodutivel
```

O script pula arquivos que ja existem. Ele nao deve baixar o mesmo arquivo novamente se o `.hdf5` final ja estiver presente.

O download costuma ser o gargalo principal. Se o servidor ficar instavel, reduza `--workers` para `2` ou `1`.

### 2. Criar Samples Processados

Extraia blocos canal-tempo dos arquivos brutos locais:

```bash
.venv/bin/python prepare_training_data.py \
  --processed-gb 100 \
  --raw-dir training_data/raw_data \
  --output-dir training_data \
  --channels-per-sample 512 \
  --samples-per-file 6 \
  --output-format npy \
  --dtype float32 \
  --normalization none
```

Isso produz arquivos como:

```text
training_data/processed_samples/sample_00000000.npy
```

Cada sample tem shape:

```text
[channels, time]
```

Exemplo:

```text
[512, 2000]
```

O script tambem escreve:

```text
training_data/processed_manifest.csv
```

Esse manifesto registra de qual arquivo bruto e de quais canais cada sample veio.

Importante: o script de processamento nao sobrescreve tudo automaticamente. Se `training_data/processed_samples/` ja tiver samples, ele continua a partir do proximo `sample_id`. Se mudar parametros como `channels-per-sample`, `dtype` ou `normalization`, use outro `--output-dir` ou limpe os samples antigos para evitar misturar datasets diferentes.

### 3. Treinar O VQ-VAE

Treine o modelo nos samples processados:

```bash
.venv/bin/python train_vqvae.py \
  --samples-dir training_data/processed_samples \
  --output-dir runs/vqvae_512ch \
  --epochs 30 \
  --batch-size 4 \
  --base-channels 64 \
  --embedding-dim 128 \
  --num-embeddings 2048 \
  --downsample-levels 4 \
  --normalize per-sample
```

Se faltar memoria de GPU, reduza:

```bash
--batch-size 2
```

ou:

```bash
--base-channels 32
```

Saidas do treino:

```text
runs/vqvae_512ch/
├── best.pt
├── interrupted.pt                        # se o treino for interrompido
├── in_progress.pt                        # checkpoint intra-epoca
├── last.pt
├── metrics.csv
└── config.json
```

### 4. Criar Samples Holdout Para Teste

Depois de gerar `training_data/processed_samples/`, crie um conjunto de teste sem sobreposicao com os arquivos brutos usados no treino:

```bash
.venv/bin/python prepare_test_data.py \
  --processed-gb 10 \
  --raw-dir training_data/raw_data \
  --output-dir training_data \
  --channels-per-sample 512 \
  --samples-per-file 6 \
  --output-format npy \
  --dtype float32 \
  --normalization none
```

Esse script escreve:

```text
training_data/processed_samples_test/sample_00000000.npy
training_data/processed_manifest_test.csv
```

Regra importante: `prepare_test_data.py` le `training_data/processed_manifest.csv` e exclui qualquer arquivo bruto `date/source_filename` que ja foi usado para gerar os samples de treino. Ou seja, o teste e holdout no nivel de arquivo HDF5 bruto, nao apenas no nivel de bloco de canais.

Se `training_data/processed_samples_test/` e `training_data/processed_manifest_test.csv` ja existirem, o script continua a partir do proximo `sample_id` e tambem evita reutilizar arquivos brutos que ja tenham sido usados em testes anteriores.

### 5. Avaliar O Checkpoint Em Dados Holdout

Avalie o melhor checkpoint em dados nunca vistos:

```bash
.venv/bin/python evaluate_vqvae.py \
  --checkpoint runs/vqvae_512ch/best.pt \
  --samples-dir training_data/processed_samples_test \
  --output-dir runs/vqvae_512ch_eval_test \
  --device cuda \
  --save-images 16
```

Saidas tipicas:

```text
runs/vqvae_512ch_eval_test/
└── results/
    ├── per_sample_metrics.csv
    ├── summary.json
    └── images/
        ├── sample_0000_raw.pgm
        ├── sample_0000_recon.pgm
        ├── sample_0000_error.pgm
        └── sample_0000_arrays.npz
```

Os arquivos `.pgm` permitem inspecao visual de `raw`, `recon` e `error` sem depender de bibliotecas extras de plot. Os arquivos `.npz` guardam os arrays numericos correspondentes.

## Decisoes De Projeto Atuais

As amostras sao blocos contiguos de canais, nao canais totalmente aleatorios. Isso e intencional, porque a CNN 2D assume vizinhanca espacial local. Ondas DAS aparecem como padroes coerentes no plano canal-tempo; sortear canais individuais destruiria essa geometria.

Uma configuracao inicial razoavel para gerar dados processados e:

```text
channels_per_sample = 512
samples_per_file = 6
```

Isso extrai cerca de:

```text
512 * 6 = 3072 canais-equivalentes por arquivo
3072 / 15000 ≈ 20.5%
```

Ou seja, uma cobertura aproximada de 1/5 dos canais por arquivo bruto.

Para prototipos menores, use:

```text
channels_per_sample = 256
samples_per_file = 4
```

## Modelo Atual

O modelo em `train_vqvae.py` e um VQ-VAE com encoder/decoder CNN 2D:

```text
entrada -> encoder CNN -> quantizador vetorial -> decoder CNN -> reconstrucao
```

Parametros importantes:

```text
--num-embeddings      numero de vetores no codebook
--embedding-dim       dimensao de cada vetor do codebook
--downsample-levels   numero de estagios 2x de downsampling no encoder
--base-channels       largura base da CNN
```

Configuracao inicial sugerida:

```text
num_embeddings = 2048
embedding_dim = 128
downsample_levels = 4
base_channels = 64
```

Com `2048` embeddings, cada indice latente requer aproximadamente:

```text
log2(2048) = 11 bits
```

## Validacao E Avaliacao

Sim, validacao e importante. O script de treino usa split aleatorio por padrao:

```text
90% treino
10% validacao
```

Metricas registradas em `metrics.csv`:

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

Indicadores iniciais de um modelo util:

```text
val_loss cai e estabiliza
val_snr_db > 10 dB como minimo inicial
val_snr_db > 15 dB e melhor
code_usage nao fica perto de zero
perplexity nao colapsa para poucos codigos
compression_ratio estimado e alto o suficiente para justificar compressao com perda
```

Para DAS, metricas globais de reconstrucao nao sao suficientes. Uma avaliacao posterior deve medir:

```text
erro espectral por banda de frequencia
visualizacao raw vs reconstrucao vs erro
residual raw - reconstrucao
preservacao de T waves e outros transientes
impacto em deteccao/picking de eventos
```

## Proximos Passos Recomendados

Outra IA ou desenvolvedor que continue este repositorio provavelmente deve priorizar:

1. Criar `evaluate_vqvae.py` para carregar `best.pt`, reconstruir samples de validacao e salvar figuras `raw/recon/error`.
2. Medir erro espectral por bandas relevantes, por exemplo `<0.5 Hz`, `1-6 Hz`, `2-7 Hz`, `6-8 Hz` e `2-25 Hz`.
3. Implementar exportacao dos indices discretos do VQ-VAE e medir tamanho real comprimido com `np.savez_compressed`, `zstd` ou outro codificador entropico.
4. Comparar reconstrucao usando VQ-VAE contra baselines simples, como decimacao de canais, downsampling temporal ou compressao `float16`.
5. Separar um conjunto de janelas com T waves conhecidas para avaliar preservacao de eventos, sem confundir isso com deteccao geral de eventos.
6. Futuramente adicionar uma cabeca de classificacao ou treinamento multi-tarefa/event-aware.

## Escopo Atual

Este repositorio atualmente implementa:

```text
1. download de subconjuntos brutos DAS
2. extracao de blocos canal-tempo
3. treino de VQ-VAE para reconstrucao/compressao com perda
```

Ainda nao implementa:

```text
treinamento event-aware
cabecas de classificacao
deteccao explicita de T waves
formato final de exportacao comprimida
avaliacao sismologica downstream completa
```

Esses itens sao extensoes naturais depois de validar reconstrucao, comportamento do codebook e taxa real de compressao.
