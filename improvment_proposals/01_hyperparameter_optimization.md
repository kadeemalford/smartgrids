## Proposta

Implementar uma etapa de otimizacao automatica dos hiperparametros do pipeline de pos-processamento e extracao de eventos do DAS, substituindo a escolha manual de thresholds e parametros heurísticos por busca sistematica guiada por metricas.

## Objetivo

Melhorar a qualidade dos picks e dos eventos associados sem treinar modelos grandes no sinal bruto.

Os ganhos esperados sao:
- reduzir falsos positivos por hora;
- manter ou aumentar recall de eventos relevantes;
- melhorar a qualidade temporal dos picks;
- tornar o pipeline mais reproduzivel e menos dependente de ajuste manual.

## Motivacao

O workflow inspecionado no artigo e nos repositorios externos usa diversos valores fixos. Exemplos identificados:
- janela e ordem da `semblance`;
- `weight_flag` no ensemble;
- thresholds de aceitacao de picks `P` e `S`;
- banda de filtro;
- overlap e blinding das janelas;
- selecao de canais;
- regras de rejeicao de ruido impulsivo.

Esses parametros aparecem como escolhas razoaveis, mas nao como resultados de uma calibracao sistematica no dominio deste repositorio.

## Onde isso encaixa no pipeline

Esta melhoria deve ser posicionada depois da geracao das amostras/janelas de avaliacao e antes de consolidar a versao final do pipeline de deteccao.

Fluxo esperado:
1. carregar dados DAS ou predições ja geradas;
2. executar o pipeline de deteccao com um conjunto candidato de hiperparametros;
3. comparar saida com referencia rotulada ou pseudo-rotulada;
4. registrar metricas;
5. escolher configuracao otima;
6. salvar configuracao final reutilizavel.

## Escopo inicial recomendado

A primeira versao deve otimizar apenas o pos-processamento. Nao deve envolver re-treino de denoiser nem dos modelos base do phase picker.

Comecar com um subset pequeno de parametros:
- `p_threshold`
- `s_threshold`
- `semblance_win`
- `semblance_order`
- `weight_flag`
- `min_interpick_distance`
- `min_channels_with_support`
- parametros simples de filtro em banda

Uma segunda iteracao pode incluir:
- selecao de subconjunto de canais;
- overlap/blinding;
- regras de supressao de ruido impulsivo.

## Algoritmos candidatos

Comecar com algo simples e robusto:
- busca em grade para baseline;
- busca aleatoria para explorar espaco maior;
- `Optuna` como opcao principal para iteracoes futuras.

Meta-heuristicas como algoritmo genetico, simulated annealing ou PSO sao validas, mas nao devem ser a primeira implementacao se uma ferramenta como `Optuna` resolver bem o problema com menos complexidade.

## Sinal de supervisao

O agente de implementacao deve decidir qual sera a referencia de avaliacao, nesta ordem de preferencia:
1. catalogo manual ou picks validados do proprio experimento;
2. eventos do artigo principal e material suplementar, quando alinhaveis ao subconjunto de dados local;
3. pseudo-ground-truth derivado do pipeline atual mais inspecao manual de um subconjunto.

Se nao houver referencia completa, ainda e possivel otimizar usando objetivos proxy, por exemplo:
- maximizar coerencia espacial media dos eventos aceitos;
- minimizar picks isolados;
- minimizar taxa de disparos em trechos conhecidos como ruido;
- maximizar estabilidade do numero de eventos sob perturbacoes pequenas de threshold.

## Funcao objetivo sugerida

Idealmente suportar multiplos modos.

Modo supervisionado:
- `F1` de picks;
- erro medio absoluto do tempo de pick;
- `precision`, `recall`;
- eventos associados corretos.

Modo semi-supervisionado:
- penalidade para picks isolados;
- penalidade para excesso de eventos por hora;
- recompensa para coerencia temporal e espacial.

Modo multiobjetivo:
- `maximize recall`
- `maximize precision`
- `minimize false_positives_per_hour`
- `minimize mean_pick_time_error`

Se for preciso reduzir a um escalar unico, usar combinacao ponderada e salvar os componentes separadamente.

## Arquitetura sugerida no repositorio

Sem assumir nomes definitivos, a implementacao deveria tender a algo como:
- um script de avaliacao do pipeline de deteccao com configuracao parametrizavel;
- um script de busca/otimizacao;
- um arquivo de configuracao salvo em `json`;
- um diretório de resultados com metricas por trial.

Estrutura plausivel:
- `optimize_detection_params.py`
- `evaluate_detection_pipeline.py`
- `configs/detection_search_space.json`
- `runs/detection_optimization/...`

## Entradas esperadas

O agente deve privilegiar reutilizar artefatos existentes e evitar recalculo desnecessario.

Entradas possiveis:
- arrays DAS brutos ou preprocessados;
- manifestos do conjunto de treino/teste ja existentes no repositorio;
- predições de ensemble ja salvas, se forem persistidas em etapa anterior;
- catalogos de referencia em `csv` ou formato simples;
- configuracao do subset de canais.

## Saidas desejadas

Minimo recomendado:
- `best_config.json`
- `trials.csv`
- `summary.json`
- figuras simples de comparacao entre configuracoes

O `summary.json` deve conter pelo menos:
- melhor conjunto de parametros;
- metrica principal;
- metricas secundarias;
- identificacao do dataset avaliado;
- timestamp;
- hash simples da configuracao, se util.

## Metricas recomendadas

Para picks:
- `precision`
- `recall`
- `f1`
- erro temporal medio e mediano
- contagem de picks por hora

Para eventos:
- numero de eventos associados
- taxa de eventos aceitos/rejeitados
- falsos positivos por hora
- porcentagem de eventos com moveout plausivel

Para robustez:
- variacao das metricas entre dias
- sensibilidade a pequenas perturbacoes de threshold

## Dataset de desenvolvimento recomendado

Nao iniciar com o conjunto inteiro. Usar um subconjunto pequeno, representativo e rapido:
- alguns arquivos de dias diferentes;
- pelo menos um trecho com evento conhecido;
- pelo menos um trecho com ruido impulsivo conhecido;
- se possivel, um trecho mais calmo como controle.

Depois validar a configuracao final em um conjunto holdout separado.

## Riscos

Principais riscos:
- overfitting dos hiperparametros ao subconjunto de validacao;
- inexistencia de referencia confiavel em parte dos dados;
- custo computacional excessivo se o pipeline completo for reexecutado a cada trial;
- metricas proxy mal alinhadas com a utilidade cientifica real.

Mitigacoes:
- separar subconjunto de busca e subconjunto de confirmacao;
- cachear saidas intermediarias;
- otimizar primeiro so o pos-processamento;
- registrar todos os trials para reproducao.

## Entregaveis minimos para considerar a proposta implementada

1. script funcional de busca de hiperparametros;
2. avaliador do pipeline com parametros externos;
3. persistencia da melhor configuracao;
4. relatorio resumido com metricas antes/depois;
5. pelo menos um experimento reproduzivel salvo em `runs/`.

## Criterio de sucesso

Esta proposta deve ser considerada bem-sucedida se produzir uma configuracao final que melhore claramente pelo menos uma destas dimensoes sem degradar severamente as outras:
- menos falsos positivos;
- melhor `F1`;
- melhor consistencia temporal dos picks;
- maior estabilidade entre dias/trechos.

## Observacao para o agente de implementacao

Nao reimplementar desnecessariamente o workflow externo completo. A prioridade e isolar o que ja existe de ensemble, thresholding e associacao, tornar parametrizavel, e construir a camada de avaliacao/otimizacao em torno disso.
