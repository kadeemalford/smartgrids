## Proposta

Implementar um classificador leve para rejeicao de falsos positivos em candidatos de eventos/sinais DAS, validavel de forma isolada sobre os dados disponiveis neste repositorio, sem exigir reproducao completa nem integracao direta com a pipeline do artigo.

## Objetivo

Reduzir candidatos espurios causados por ruido instrumental, ruido impulsivo e estruturas pouco plausiveis no espaco-tempo usando:
- um gerador simples de candidatos;
- features extraidas diretamente dos dados DAS brutos ou processados;
- um modelo pequeno e rapido de treinar.

O objetivo nao e provar que a pipeline original do artigo foi substituida, e sim demonstrar experimentalmente que existe uma camada leve de filtragem com potencial real de melhorar um workflow de deteccao downstream se acoplada depois.

## Enquadramento Cientifico Esperado

O artigo principal descreve:
- ruido instrumental especifico do experimento;
- disparos espurios que precisam ser removidos;
- importancia de coerencia espacial e temporal para distinguir sinais fisicos de artefatos.

Esta proposta deve explorar exatamente essa lacuna.

O agente autonomo nao deve tentar reproduzir `ELEP`, `PyOcto`, denoiser, associacao completa ou ensemble original. Em vez disso, deve produzir uma prova isolada, reproduzivel e honesta de que um filtro leve sobre candidatos pode:
- reduzir falsos positivos por hora;
- melhorar precision dos candidatos aceitos;
- manter recall aceitavel sobre um pequeno conjunto de eventos conhecidos.

## Tese Minima Defensavel

Se a implementacao for bem sucedida, a afirmacao defensavel nao deve ser:
- "o pipeline do artigo foi melhorado diretamente"

e sim:
- "um filtro leve baseado em features espaciais, temporais e espectrais dos dados DAS reduz candidatos espurios em subconjuntos reais do experimento e constitui uma extensao plausivel para pipelines de deteccao offshore DAS multiplexado"

Esse enquadramento e mais consistente com o estado atual do repositorio e com a meta de reprodutibilidade isolada.

## Onde isso encaixa conceitualmente

Fluxo experimental recomendado:
1. carregar subconjuntos do dataset real, preferencialmente a partir dos `.hdf5` ou dos samples ja processados;
2. gerar candidatos com um detector simples e permissivo;
3. extrair features por candidato;
4. rotular um subconjunto pequeno mas confiavel;
5. treinar e validar um classificador leve;
6. medir antes/depois da filtragem;
7. salvar artefatos reproduziveis.

Importante: essa geracao de candidatos pode ser simples. Nao precisa emular a pipeline do artigo. Ela so precisa ser consistente e documentada, porque o foco da proposta e a etapa de rejeicao de falsos positivos.

## Qual deve ser a entrada desta melhoria

O agente deve priorizar implementacao isolada sobre dados locais. As entradas aceitaveis, em ordem pratica, sao:

1. `training_data/raw_data/.../*.hdf5`
2. `training_data/processed_samples/*.npy` e `training_data/processed_samples_test/*.npy`
3. manifestos `training_data/processed_manifest.csv` e `training_data/processed_manifest_test.csv`

Se usar `.hdf5`, melhor para argumentar proximidade com o dado original do artigo.
Se usar samples processados `[canal, tempo]`, melhor para iteracao rapida e reproducibilidade local.

O agente pode escolher qualquer uma dessas rotas, mas deve justificar a escolha no relatorio final.

## Recomendacao De Escopo

Priorizar classificacao no nivel de candidato de evento, nao de pick individual.

Razao:
- e mais isolavel;
- exige menos suposicoes sobre fase `P`/`S`;
- se alinha melhor ao problema de rejeitar ruido impulsivo e eventos espurios;
- conversa melhor com a estrutura espacial do DAS.

## Geracao De Candidatos Recomendada

Nao complicar a etapa de deteccao inicial.

Um baseline suficiente pode ser:
- filtro em banda simples;
- energia local ou envelope;
- coerencia entre canais proximos;
- regra permissiva de pico + suporte multicanal.

O importante e gerar candidatos demais, nao de menos. O classificador aprende a rejeitar o excedente.

## Modelos Candidatos

Escolher algo simples, interpretavel e rapido.

Ordem recomendada:
1. regressao logistica como baseline interpretavel;
2. random forest como baseline nao linear robusto;
3. gradient boosting como modelo principal, se a complexidade ainda estiver aceitavel.

Evitar dependencias pesadas desnecessarias se `scikit-learn` resolver bem.

## Dependencias

Se necessario, o agente pode adicionar dependencias leves e justificadas, por exemplo:
- `scikit-learn`

Evitar bibliotecas mais pesadas se nao houver ganho claro.

## Features Candidatas

O valor da proposta depende mais das features do que do modelo.

Features recomendadas para primeira iteracao:
- score maximo do candidato;
- energia total da janela;
- energia por bandas de frequencia;
- razao pico/fundo;
- largura temporal do pico;
- kurtosis local;
- numero de canais com suporte;
- fracao de canais com suporte;
- dispersao temporal entre canais com suporte;
- correlacao media entre canais vizinhos;
- proxy de moveout plausivel;
- diferenca entre maior e segundo maior pico;
- concentracao espacial de energia;
- semelhanca/coerencia espacial local.

Features especificamente motivadas pelo artigo e suplemento:
- energia concentrada na faixa `6-8 Hz` como indicador de ruido instrumental;
- candidatos quase simultaneos demais entre muitos canais para propagacao fisica plausivel;
- alta amplitude com baixa coerencia espacial;
- candidatos extremamente localizados em poucos canais.

## Labels

Esta proposta so e convincente se a rotulagem for pequena, limpa e rastreavel.

Fontes de rotulo, em ordem de preferencia:
1. eventos conhecidos do artigo e do suplementar alinhados ao subconjunto local;
2. rotulagem manual de um subconjunto pequeno de candidatos gerados localmente;
3. eventos negativos escolhidos em trechos conhecidos de ruido instrumental ou ruido impulsivo.

Nao tentar rotular tudo.

Melhor estrategia:
1. selecionar alguns trechos com evento conhecido;
2. selecionar alguns trechos com ruido evidente;
3. gerar candidatos permissivos;
4. rotular apenas os candidatos mais informativos.

## Dataset De Desenvolvimento Recomendado

O agente deve montar um subconjunto pequeno e rapido, mas representativo.

Idealmente incluir:
- pelo menos um trecho com evento conhecido do artigo principal;
- pelo menos um trecho com ruido impulsivo ou instrumental visivel;
- pelo menos um trecho mais calmo como controle;
- mais de um dia, se possivel, para reduzir overfitting temporal.

Se o alinhamento exato dos eventos conhecidos com os dados locais for dificil, isso deve ser dito explicitamente. Nessa situacao, o agente pode usar:
- rotulagem manual de um conjunto pequeno de candidatos;
- trechos negativos bem definidos;
- e relatar a limitacao sem forcar conclusoes maiores do que os dados suportam.

## Validacao Recomendada

Como esta melhoria deve ser validada isoladamente, a avaliacao deve focar em comparacoes antes/depois sobre o mesmo gerador de candidatos.

Separacao recomendada:
- treino e validacao em trechos diferentes;
- idealmente holdout por arquivo bruto ou por dia;
- se houver poucos positivos, pelo menos separar por arquivo ou por bloco temporal.

## Baselines Obrigatorios

Sem baseline, a proposta perde credibilidade.

O agente deve comparar pelo menos:
1. candidatos brutos sem classificador;
2. regra heuristica simples de rejeicao;
3. regressao logistica;
4. modelo leve principal escolhido.

## Metricas Recomendadas

Minimo recomendado:
- `precision`
- `recall`
- `f1`
- `precision-recall curve`, se viavel
- falsos positivos por hora
- numero de candidatos aceitos antes/depois

Metricas adicionais muito uteis:
- taxa de retencao dos eventos conhecidos;
- fracao de candidatos com coerencia espacial plausivel antes/depois;
- variacao das metricas entre dias/trechos.

## Arquitetura Sugerida No Repositorio

O agente nao precisa seguir estes nomes exatamente, mas deve manter separacao clara entre etapas.

Estrutura plausivel:
- `detection/extract_detection_features.py`
- `detection/train_false_positive_filter.py`
- `detection/apply_false_positive_filter.py`
- `runs/false_positive_filter/...`

Tambem pode ser util persistir:
- dataset tabular em `csv`;
- subconjunto rotulado;
- modelo serializado;
- relatorio resumido em `json`.

## Saidas Minimas Esperadas

1. extrator de features reproduzivel;
2. dataset tabular salvo em arquivo;
3. baseline sem classificador;
4. pelo menos um classificador leve treinado;
5. comparacao antes/depois em subconjunto holdout;
6. relatorio curto explicando limites da validacao.

## Riscos

Principais riscos:
- rotulos escassos demais;
- features dependentes demais do gerador de candidatos;
- melhora artificial apenas no subconjunto anotado;
- filtro agressivo reduzindo recall de eventos reais.

Mitigacoes:
- usar holdout por trecho ou por arquivo;
- registrar scores do classificador, nao so decisao binaria;
- salvar candidatos antes/depois;
- relatar explicitamente onde a evidencia e forte e onde e apenas sugestiva.

## Criterio De Sucesso

Esta proposta deve ser considerada bem-sucedida se demonstrar, em dados nao usados no treino:
- reducao clara de falsos positivos por hora; e
- precision melhor que o baseline bruto;

sem degradar severamente a retencao dos poucos eventos positivos conhecidos ou rotulados.

## Observacao Final Para O Agente Autonomo

Prioridade maxima:
- implementar algo simples;
- validavel com o dataset local;
- com conclusoes proporcionais ao que os dados realmente permitem afirmar.

Nao gastar tempo tentando reconstruir o workflow completo do artigo.
O foco deve ser uma extensao modular, reproduzivel e cientificamente honesta sobre o problema de rejeicao de falsos positivos em DAS multiplexado offshore.
