## Proposta

Implementar um refinador leve de picks baseado nas saídas dos modelos do ensemble, inspirado no `meta picker` encontrado no `ELEP`, mas adaptado ao pipeline e aos dados deste repositorio.

## Objetivo

Refinar temporalmente os picks candidatos e, opcionalmente, melhorar a selecao do pico correto quando o ensemble simples produz varias respostas proximas.

O foco desta proposta nao e substituir os modelos base, e sim melhorar a leitura combinada das suas saídas.

## Motivacao

O `ELEP` ja inclui uma abordagem compatível com esta ideia:
- usa as curvas de probabilidade dos modelos base;
- recorta uma janela curta ao redor do candidato;
- aplica uma CNN pequena (`ensemble_regressor_cnn`);
- retorna a posicao refinada do pick dentro da janela.

Essa abordagem e interessante porque:
- o modelo e muito menor que um denoiser ou um modelo fim-a-fim no sinal bruto;
- a entrada e compacta e derivada de probabilidades, nao do DAS bruto;
- o custo de treino e baixo;
- ha afinidade direta com o pipeline ja usado no artigo.

## O que foi encontrado no codigo externo

No `ELEP`, existe:
- `ensemble_regressor_cnn` em `ELEP/elep/ensemble_learners.py`;
- tutoriais de treino em `docs/tutorials/example_metalearner_training.ipynb`;
- pesos pre-treinados para `P` e `S` em `ELEP/models/`;
- exemplo de uso no tutorial de broadband continuous data.

O modelo recebe algo da forma:
- `1 x N_models x T_window`

No exemplo lido:
- `N_models = 6`
- `T_window = 2000`

e retorna uma posicao relativa do pick dentro da janela.

## Escopo recomendado

Primeira versao:
- manter os modelos base atuais;
- manter a deteccao inicial por threshold/semblance;
- usar o meta-picker apenas para refinar o timestamp final do pick.

Nao comecar tentando usar o meta-picker para detectar eventos do zero.

## Variantes de implementacao

Tres caminhos validos, em ordem de prioridade:

1. **Inferencia com pesos pre-treinados do ELEP**
- menor custo inicial;
- bom para prova de conceito;
- serve para verificar compatibilidade com os dados locais.

2. **Re-treino do mesmo modelo pequeno no dominio local**
- custo ainda baixo;
- mais chance de ganho real;
- boa opcao se houver rotulos ou pseudo-rótulos confiaveis.

3. **Substituicao por modelo ainda mais simples**
- regressao ridge, MLP pequena, gradient boosting sobre features extraidas das curvas.

Se for preciso escolher um unico caminho inicial, usar `2`, mas somente depois de validar `1` rapidamente.

## Onde isso encaixa no pipeline

Fluxo alvo:
1. gerar predições dos modelos do ensemble;
2. combinar por `semblance` ou metodo equivalente;
3. encontrar picos candidatos com thresholds permissivos;
4. para cada candidato, extrair uma janela curta das saidas de todos os modelos base;
5. passar essa janela pelo meta-picker;
6. substituir ou ajustar o timestamp do pick;
7. seguir para associacao de eventos.

## Entrada sugerida para o meta-picker

Preferir trabalhar sobre saidas de probabilidade empilhadas por modelo e fase.

Exemplo conceitual:
- entrada `P`: tensor com as predições `P` dos modelos base ao redor do candidato;
- entrada `S`: tensor com as predições `S` dos modelos base ao redor do candidato.

Evitar misturar sinal bruto nessa primeira versao. Isso mantera o custo baixo e a proposta focada.

## Janela de contexto

O tutorial do `ELEP` usa janela de `2000` amostras ao redor do candidato, com deslocamento aleatorio durante treino.

O agente de implementacao deve confirmar:
- taxa de amostragem usada no pipeline local;
- se `2000` amostras continua sendo uma janela apropriada;
- se vale testar janelas menores para reduzir custo e sensibilidade a ruído.

## Fontes de supervisao

Opcoes, da melhor para a mais pragmatica:
1. picks manuais confiaveis;
2. picks de eventos confirmados do artigo/suplementar alinhados ao dado local;
3. picks produzidos por pipeline atual com verificacao humana parcial;
4. pseudo-rótulos de alta confianca obtidos por consenso forte entre modelos e coerencia espacial.

Se os rotulos forem escassos, um dataset pequeno e limpo pode ser suficiente, porque o modelo e compacto.

## Arquitetura sugerida no repositorio

Separar claramente tres responsabilidades:
- geracao das janelas de meta-picking;
- treino/avaliacao do modelo pequeno;
- inferencia integrada ao pipeline principal.

Estrutura plausivel:
- `prepare_meta_picker_data.py`
- `train_meta_picker.py`
- `apply_meta_picker.py`
- `runs/meta_picker/...`

## Metricas recomendadas

Como esta proposta e de refinamento temporal, medir pelo menos:
- erro absoluto medio do tempo do pick;
- erro absoluto mediano;
- porcentagem de picks dentro de tolerancias fixas, por exemplo `<= 0.1s`, `<= 0.25s`, `<= 0.5s`;
- impacto em `precision`/`recall` final da associacao de eventos.

Comparar sempre contra o baseline sem meta-picker.

## Baselines obrigatorios

Antes de usar o modelo pequeno, comparar com alternativas triviais:
- argmax direto da `semblance`;
- argmax do modelo base mais confiavel;
- media ponderada ou centroide local dos modelos.

Isso e importante porque o ganho do meta-picker pode ser pequeno se os baselines simples ja resolverem bem o problema.

## Custo esperado

Esta proposta e explicitamente pensada para nao parecer com o treino do VQ-VAE.

O agente de implementacao deve perseguir estas propriedades:
- treino em minutos ou poucas horas, nao dezenas de horas;
- dataset pequeno o suficiente para iteracao rapida;
- capacidade de rodar em CPU, mesmo que GPU ajude.

## Riscos

Principais riscos:
- os pesos pre-treinados do `ELEP` nao generalizarem bem para o dominio offshore DAS multiplexado;
- ausencia de rotulos temporais confiaveis;
- ganho temporal pequeno demais para justificar a complexidade extra;
- refinamento melhorar picks individualmente, mas nao o resultado final de associacao.

Mitigacoes:
- primeiro validar pesos pre-treinados como baseline rapido;
- se necessario, re-treinar localmente com poucos exemplos;
- medir impacto no nivel de evento, nao apenas no nivel de pick.

## Entregaveis minimos

1. gerador de janelas para meta-picking;
2. baseline sem meta-picker;
3. inferencia com meta-picker pequeno;
4. avaliacao temporal antes/depois;
5. modelo salvo e configuracao usada.

## Variante ainda mais simples, se o agente quiser reduzir escopo

Se treinar a CNN pequena ainda parecer desnecessario no inicio, implementar primeiro uma versao sem treino usando apenas regras sobre as curvas do ensemble:
- argmax restrito a uma janela local;
- centroide de probabilidade local;
- pico mais consistente entre modelos.

Isso pode servir como baseline forte antes de adicionar o meta-picker treinado.

## Criterio de sucesso

Esta proposta deve ser considerada bem-sucedida se conseguir pelo menos um dos seguintes ganhos em validacao holdout:
- reduzir erro temporal dos picks;
- melhorar alinhamento entre canais;
- aumentar taxa de associacao correta de eventos;
- reduzir picks duplos ou ambiguos em torno do mesmo candidato.

## Observacao para o agente de implementacao

Como o repositorio atual ainda nao tem a parte de deteccao implementada localmente, a prioridade deve ser escrever essa melhoria de forma modular e plugar no pipeline futuro sem assumir uma organizacao identica aos notebooks externos. O design deve ser orientado a scripts reproduziveis e arquivos persistidos, nao a notebook-first.
