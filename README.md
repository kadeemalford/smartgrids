# Extensao Do Artigo De DAS Multiplexado

Este repositorio nao tem como objetivo apenas reproduzir um pipeline tecnico isolado. A proposta real do projeto e usar o artigo de referencia em `bibliography/artigo_smartgrid_das.pdf` como base e, a partir dele, desenvolver melhorias metodologicas que possam sustentar um novo artigo descrevendo o que foi alterado, testado e observado.

A primeira frente implementada neste repositorio foi a compactacao dos dados de saida do DAS com VQ-VAE. Esse ponto nao e o foco central do artigo de referencia, mas aparece como uma direcao relevante dado o volume de dados envolvido em aquisicoes continuas. Mais recentemente, o repositorio passou a incluir tambem uma frente leve de deteccao e calibracao de pos-processamento, pensada como infraestrutura experimental para testar melhorias downstream sem depender de novos modelos grandes.

O foco atual e um pipeline simples e reproduzivel para:

1. baixar arquivos HDF5 brutos do experimento;
2. extrair amostras canal-tempo processadas;
3. treinar um VQ-VAE convolucional 2D;
4. criar um conjunto holdout de teste sem sobreposicao com treino;
5. avaliar checkpoints e salvar metricas e reconstrucoes;
6. testar uma camada leve de deteccao/pos-processamento sobre samples ja extraidos;
7. calibrar hiperparametros dessa etapa com avaliacao reproduzivel.

Em termos práticos:

```text
arquivos HDF5 brutos -> samples [canal, tempo] -> VQ-VAE -> codigos discretos -> reconstrucao
```

## Contexto

O artigo de referencia investiga o uso de DAS multiplexado em cabos submarinos, mostrando a viabilidade de monitoramento continuo de eventos sismicos e de dinamica oceanica sem prejudicar a comunicacao na fibra. Dentro desse contexto, um problema pratico importante permanece em aberto: o custo de armazenar, transmitir e reutilizar grandes volumes de dados DAS gerados continuamente.

Este projeto parte desse ponto para propor uma extensao metodologica. Em vez de atacar diretamente toda a cadeia analitica do artigo original, a etapa inicial aqui foi isolar o problema de representacao compacta dos dados de saida do DAS e testar uma abordagem baseada em VQ-VAE. A ideia e produzir uma base experimental que, mais adiante, possa ser incorporada a um novo artigo como uma contribuicao complementar ao trabalho de referencia.

Em outras palavras, o repositorio atual deve ser lido como uma infraestrutura experimental para melhorias incrementais sobre o artigo base. A parte mais madura e a compactacao aprendida dos dados DAS com avaliacao quantitativa e qualitativa da reconstrucao. A camada de deteccao leve adicionada depois ainda e exploratoria e deve ser entendida como suporte para estudos downstream reproduziveis, nao como reproducao da pipeline cientifica completa do artigo.

## Proposta Do Projeto

De forma resumida, a proposta deste projeto e:

1. partir do artigo `bibliography/artigo_smartgrid_das.pdf` como referencia cientifica principal;
2. identificar pontos tecnicos ainda pouco explorados ou apenas comentados no artigo original;
3. implementar e medir melhorias incrementais sobre esse trabalho;
4. consolidar essas modificacoes em um novo artigo explicando motivacao, metodo, resultados e implicacoes.

No estado atual do repositorio, a melhoria mais madura e a modelagem de compactacao com VQ-VAE para dados DAS multiplexados. Alem dela, o repositorio ja inclui uma primeira base para experimentos de deteccao leve e otimizacao de hiperparametros em pos-processamento.

## Estrutura Do Repositorio

```text
.
├── bibliography/                         # Artigos e materiais suplementares
├── data/                                 # Download e preparacao de dados DAS
├── detection/                            # Deteccao leve e otimizacao de hiperparametros
├── ooi24_data_example_and_cable_info.ipynb
├── requirements.txt
├── vqvae/                                # Treino e avaliacao de compactacao com VQ-VAE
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
.venv/bin/python data/download_training_data.py --gb 20 --workers 4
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
.venv/bin/python data/prepare_test_data.py \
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
.venv/bin/python vqvae/evaluate_vqvae.py \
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

O script reutiliza a configuracao principal do checkpoint quando apropriado, especialmente `normalize`, e ativa autocast em CUDA quando o checkpoint foi treinado com AMP. Por padrao, a avaliacao usa o sample completo; `--crop-time` na avaliacao passa a ser um crop central deterministico.

Arquivos gerados:

1. `summary.json`: medias agregadas da avaliacao;
2. `per_sample_metrics.csv`: metricas por sample;
3. `images/*.pgm`: visualizacao simples de `raw`, `recon` e `error`;
4. `images/*_arrays.npz`: arrays numericos correspondentes.

Metricas adicionais da avaliacao atual:

1. `mse_denorm`, `rmse_denorm`, `mae_denorm`: erros na escala original do sample;
2. `rmse_rel`, `mae_rel`: erros relativos a energia/amplitude da janela;
3. `corr_coef`: correlacao entre sample original e reconstruido;
4. metricas espectrais por banda, por exemplo `band_0_1Hz_mse` e `band_0_1Hz_power_error_rel`.

## Modelo Atual De Compactacao

O modelo implementado em `vqvae/train_vqvae.py` e um VQ-VAE convolucional 2D:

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

## Metricas De Compactacao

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
mse_denorm
rmse_denorm
mae_denorm
rmse_rel
mae_rel
corr_coef
rms_original
band_*_mse
band_*_power_error_rel
```

Interpretacao rapida:

1. `snr_db` e `psnr_db` ajudam a medir fidelidade de reconstrucao;
2. `perplexity` e `code_usage` ajudam a detectar colapso do codebook;
3. `compression_ratio` e uma estimativa baseada no numero de indices latentes e em `--input-bits`.

## Resultados Atuais Do VQ-VAE

O experimento mais recente de avaliacao do checkpoint `runs/vqvae_512ch/best.pt` sobre `training_data/processed_samples_test` produziu um conjunto de resultados ja suficientemente informativo para documentar o comportamento da versao atual do modelo.

Resumo agregado da avaliacao atual:

```text
num_samples: 2442
compression_ratio: 744.73
snr_db: 9.09
psnr_db: 27.47
corr_coef: 0.9017
rmse_denorm: 0.3386
mae_denorm: 0.2441
rmse_rel: 0.3861
mae_rel: 0.3830
global_unique_codes: 1141 / 2048
global_code_usage: 0.5571
```

Leitura rapida desses numeros:

1. o modelo atinge compressao alta, com perda controlada mas nao desprezivel;
2. a correlacao alta indica preservacao razoavel da estrutura global dos sinais;
3. a diferenca entre medias e medianas sugere a existencia de samples mais dificeis ou outliers;
4. o erro espectral cresce nas bandas mais altas, especialmente em `10-25 Hz`, o que indica maior dificuldade em preservar detalhes de alta frequencia.

Os artefatos da avaliacao ficam organizados em:

```text
runs/vqvae_eval/results/
├── summary.json
├── per_sample_metrics.csv
└── images/
    ├── sample_XXXX_raw.pgm
    ├── sample_XXXX_recon.pgm
    ├── sample_XXXX_error.pgm
    └── sample_XXXX_arrays.npz
```

Como interpretar essa estrutura:

1. `summary.json` concentra a visao agregada do experimento e serve como referencia principal para texto, tabelas e comparacoes globais;
2. `per_sample_metrics.csv` permite localizar distribuicoes, outliers e exemplos representativos para figuras;
3. `images/` oferece evidencia visual direta da qualidade de reconstrucao;
4. `*_arrays.npz` preserva os arrays numericos correspondentes para inspecoes e figuras futuras com maior controle.

Observacao para um agente autonomo que venha a apoiar a escrita do artigo no futuro:

1. usar `summary.json` para montar a narrativa principal de compressao versus fidelidade;
2. usar `per_sample_metrics.csv` para selecionar exemplos bons, medianos e ruins;
3. cruzar as metricas globais com as imagens salvas para escolher figuras explicativas;
4. destacar que esta etapa do projeto avalia a viabilidade da compactacao aprendida como extensao ao artigo base, e nao a substituicao de toda a pipeline cientifica do trabalho original.

## Decisoes Atuais De Projeto

As decisoes mais importantes refletidas no codigo hoje sao:

1. amostras sao blocos contiguos de canais, preservando estrutura espacial local;
2. o conjunto de teste e separado por arquivo bruto inteiro;
3. a avaliacao salva artefatos simples em PGM/NPZ, sem depender de bibliotecas extras de visualizacao;
4. o pipeline de pre-processamento evita transformacoes especificas de evento ou rotulagem;
5. o treinamento prioriza reconstrucao e compressao, nao deteccao downstream.

## Estado Atual Do Escopo

Atualmente o repositorio implementa de forma mais consolidada a primeira melhoria concreta sobre o artigo de referencia:

```text
download de HDF5 brutos
geracao de samples processados de treino
geracao de samples holdout de teste
treino de VQ-VAE com checkpoints
avaliacao com metricas e reconstrucoes salvas em disco
```

Tambem passa a incluir uma primeira camada leve para exploracao de deteccao downstream sem modelos grandes adicionais:

```text
avaliacao de deteccao heuristica em samples [canal, tempo]
otimizacao automatica de hiperparametros do pos-processamento
persistencia de best_config.json, trials.csv e summary.json
```

Ou seja, hoje o foco principal do projeto ainda esta concentrado em responder se uma abordagem de compactacao baseada em VQ-VAE consegue representar dados DAS multiplexados com uma relacao util entre taxa de compressao e fidelidade de reconstrucao.

Em paralelo, o repositorio ja contem uma segunda frente experimental, ainda em fase inicial, para testar mecanismos leves de deteccao, filtragem e calibracao de pos-processamento sobre subsets do mesmo dataset.

Ainda nao implementa, de forma completa, as proximas possiveis extensoes sobre o artigo base:

```text
exportacao final de um formato comprimido pronto para producao
avaliacao downstream sismologica/event-aware
rotulagem automatica de eventos
treinamento multi-tarefa ou classificacao
```

## Deteccao Leve E Otimizacao

Como primeira extensao no eixo de pos-processamento e extracao de sinais relevantes, o repositorio agora inclui uma pipeline leve e parametrizavel baseada em:

1. filtro em banda simples no dominio da frequencia;
2. score temporal combinando energia, suporte multi-canal e `semblance`;
3. regras minimas de aceitacao de eventos coerentes entre canais;
4. busca automatica de hiperparametros por `random search` ou `grid search`.

Arquivos principais dessa etapa:

```text
detection/pipeline.py
detection/evaluate_detection_pipeline.py
detection/optimize_detection_params.py
detection/configs/search_space.json
```

Essa versao foi desenhada para funcionar sobre os samples ja gerados pelo repositorio, sem depender de re-treino de denoiser ou phase picker externo. O objetivo imediato e criar uma base reproduzivel para calibracao de thresholds e parametros heurísticos e para testes isolados de melhorias downstream. Ela nao deve ser lida, por enquanto, como reproducao local da pipeline completa do artigo.

### Filtro Leve De Falsos Positivos

Como extensao modular sobre a deteccao leve, o repositorio agora tambem suporta uma etapa opcional de rejeicao de falsos positivos baseada em features tabulares extraidas por candidato de evento.

Arquivos principais dessa etapa:

```text
detection/extract_detection_features.py
detection/false_positive_filter.py
detection/train_false_positive_filter.py
detection/apply_false_positive_filter.py
```

Ideia central:

1. usar a pipeline leve atual como gerador permissivo de candidatos;
2. extrair features espaciais, temporais e espectrais por candidato;
3. rotular candidatos por pareamento com eventos de referencia ou anotacao manual;
4. treinar um classificador pequeno em `scikit-learn`;
5. comparar candidatos brutos, heuristica simples e classificador treinado.

Features atualmente extraidas incluem, entre outras:

```text
score e energia do candidato
semblance e suporte multicanal
dispersao temporal dos picks entre canais
correlacao media entre canais vizinhos
proxy linear de moveout e ajuste r2
concentracao espacial de energia
energia relativa em bandas 1-3, 3-6, 6-8 e 8-12 Hz
```

Observacao importante:

1. a faixa `6-8 Hz` foi incluida explicitamente por causa do ruido instrumental descrito no artigo e no suplemento;
2. esse filtro nao substitui a pipeline do artigo original;
3. ele serve como camada leve de rejeicao de candidatos espurios em dados DAS multiplexados.

### Extrair Features De Candidatos

Exemplo usando o mesmo conjunto de teste da deteccao leve:

```bash
.venv/bin/python detection/extract_detection_features.py \
  --samples-dir training_data/processed_samples_test \
  --manifest training_data/processed_manifest_test.csv \
  --output-csv runs/false_positive_filter/features.csv \
  --summary-json runs/false_positive_filter/extraction_summary.json \
  --sample-limit 128
```

Se houver referencias e voce quiser rotular automaticamente deteccoes nao pareadas como negativas:

```bash
--reference-csv path/to/reference_events.csv \
--label-unmatched-as-negative
```

### Treinar O Classificador

Exemplo com `gradient_boosting`:

```bash
.venv/bin/python detection/train_false_positive_filter.py \
  --features-csv runs/false_positive_filter/features.csv \
  --output-dir runs/false_positive_filter/model \
  --model-type gradient_boosting
```

Saidas tipicas:

```text
runs/false_positive_filter/model/
├── model.pkl
├── summary.json
├── train_predictions.csv
└── holdout_predictions.csv
```

O `summary.json` compara pelo menos tres baselines no holdout:

1. candidatos brutos sem filtro;
2. regra heuristica simples;
3. classificador leve treinado.

### Aplicar O Filtro Treinado

Depois de treinar, aplique o modelo aos candidatos extraidos:

```bash
.venv/bin/python detection/apply_false_positive_filter.py \
  --features-csv runs/false_positive_filter/features.csv \
  --model runs/false_positive_filter/model/model.pkl \
  --output-csv runs/false_positive_filter/accepted_events.csv \
  --summary-json runs/false_positive_filter/apply_summary.json
```

O script salva:

1. candidatos aceitos em `accepted_events.csv`;
2. candidatos rejeitados em `accepted_events_rejected.csv`.

### Avaliar Uma Configuracao

Exemplo usando samples de teste e o manifesto correspondente:

```bash
.venv/bin/python detection/evaluate_detection_pipeline.py \
  --samples-dir training_data/processed_samples_test \
  --manifest training_data/processed_manifest_test.csv \
  --output-dir runs/detection_eval \
  --sample-limit 128
```

Saidas tipicas:

```text
runs/detection_eval/
├── summary.json
├── detections.csv
└── per_sample_metrics.csv
```

Se houver referencias em CSV, a avaliacao supervisionada tambem salva o pareamento com os eventos de referencia:

```bash
--reference-csv path/to/reference_events.csv
```

Formato minimo esperado do CSV de referencia:

```text
sample_id,sample_path,event_time_s
```

Campos alternativos aceitos:

```text
event_time_epoch
event_time_index
```

### Otimizar Hiperparametros

Exemplo de busca aleatoria:

```bash
.venv/bin/python detection/optimize_detection_params.py \
  --samples-dir training_data/processed_samples_test \
  --manifest training_data/processed_manifest_test.csv \
  --output-dir runs/detection_optimization \
  --search-space-json detection/configs/search_space.json \
  --num-trials 32 \
  --sample-limit 128
```

Saidas tipicas:

```text
runs/detection_optimization/
├── best_config.json
├── summary.json
└── trials.csv
```

Os hiperparametros iniciais expostos nessa etapa sao:

```text
p_threshold
s_threshold
semblance_win
semblance_order
weight_flag
min_interpick_distance
min_channels_with_support
bandpass_low_hz
bandpass_high_hz
```

## Observacoes Praticas

1. `data/prepare_training_data.py` e `data/prepare_test_data.py` podem reutilizar arquivos HDF5 ja baixados localmente;
2. `data/prepare_test_data.py` depende do manifesto de treino para garantir separacao holdout;
3. `vqvae/evaluate_vqvae.py` pode ser usado tanto em `processed_samples_test` quanto em qualquer outro diretorio de samples compativel;
4. se voce alterar a convenção de dataset HDF5, caminhos ou formatos de sample, vale revisar os defaults documentados aqui e nos argumentos de cada script.
