# 4.2 · Visualizações; robustez, interpretabilidade e custo

> Dona: Laura · Orçamento: parte das páginas da §4
>
> **Estado: esqueleto.** A prosa que não depende de número está escrita. Cada lacuna é
> marcada com `«falta: … ← arquivo»` e o arquivo citado é o que a preenche. Nenhum número
> desta seção é digitado à mão: as figuras e tabelas saem de `src/figuras_final.py`,
> `src/robustez_final.py` e `src/interpretar_final.py`, que leem `reports/final/` da execução
> oficial; o custo sai de `src/final/custo.py`.

## Curvas ROC e matrizes de confusão médias

A curva ROC mostra, para cada corte possível da probabilidade prevista, a fração de sucessos
encontrados contra a fração de fracassos chamados de sucesso. A curva de cada modelo é a média
vertical das dez curvas de fold, interpolada numa grade comum, com a faixa de um desvio entre
folds; a AUC da legenda é a média das AUC de fold, a mesma da tabela da §4.1.

«falta: curvas ROC médias dos oito modelos ← `reports/figuras/final/fig-lf-roc.png`»

O que ler na figura é onde as curvas se separam. Duas curvas com a mesma AUC podem se cruzar: uma
acerta mais no começo, entre os filmes de maior probabilidade, a outra no meio. Para quem decide
fomento, o começo da curva é o que importa, porque é ali que estão os filmes que o modelo
apontaria com mais confiança.

«falta: em que trecho as curvas se separam, e se o melhor modelo na AUC domina a curva inteira ←
`reports/final/interpretacao/roc_media.csv`»

A matriz de confusão média é a média das contagens dos dez folds de teste, cerca de 259 filmes
cada, com o corte em 0,5. Ao lado da contagem vai a proporção da linha: na linha dos sucessos, ela
é a revocação.

«falta: matrizes médias dos oito modelos ← `reports/figuras/final/fig-lf-matrizes.png`»

«falta: modelo com maior revocação e o preço dela em falsos positivos ←
`reports/final/interpretacao/matrizes_medias.csv`»

## Robustez

As três checagens da Entrega 2 foram repetidas para o melhor pipeline de cada modelo, com o
hiperparâmetro escolhido na execução oficial.

**Validação temporal.** Treino com os filmes até 2017 e teste com os 1.068 filmes de 2018 em
diante, a validação que a Entrega 1 defendeu (D11). Na Entrega 2 ela separou combinações que
empatavam em validação cruzada: o baseline caiu de 0,827 para 0,588 de AUC, a melhor combinação
de 0,853 para 0,793. A pergunta aqui é se a ordem dos oito modelos nos 10 folds sobrevive ao
futuro.

«falta: AUC nos 10 folds contra AUC temporal, por modelo ←
`reports/figuras/final/fig-lf-robustez-temporal.png` e `reports/final/robustez/temporal.csv`»

O teste temporal inclui 2020, em que só 10,2% dos filmes são sucesso porque o limiar vem de 2019,
e 2021, com 34,9%. A prevalência do teste fica registrada em `temporal.csv` para que a queda de
AUC não seja confundida com essa mudança de proporção.

**Troca do corte do alvo.** O mesmo pipeline, nos mesmos 10 folds, com o alvo em P50 e P90 do ano
anterior. Uma conclusão que só vale em P75 é efeito da definição de sucesso, não do modelo.

«falta: AUC por corte e correlação de Spearman entre as ordens dos modelos ←
`reports/figuras/final/fig-lf-robustez-limiar.png` e `reports/final/robustez/limiar_spearman.csv`»

Com oito modelos a correlação de Spearman tem pouco poder; o valor-p sai junto, e uma correlação
alta sem significância é lida como ausência de evidência de mudança, não como prova de
estabilidade.

**Ficção e documentário.** Cada filme é previsto pelo modelo do fold em que ele foi teste, e o
acerto é medido separadamente nos dois gêneros. Na Entrega 2 a melhor combinação encontrava 82,6%
dos sucessos de ficção e só 11,8% dos de documentário.

«falta: revocação e AUC por gênero, por modelo ← `reports/figuras/final/fig-lf-robustez-genero.png`
e `reports/final/robustez/genero.csv`»

## Interpretabilidade

**Importância por permutação.** Em cada fold externo, o modelo ajustado no treino é avaliado no
teste com os valores de um atributo embaralhados entre os filmes; a queda de AUC é a dependência
do modelo naquele atributo. A conta é feita nas 18 colunas originais, então distribuidora conta
uma vez, tenha virado uma coluna ou oitenta, e vale igual para os oito modelos, inclusive kNN e
MLP, que não têm importância própria. Atributos correlacionados dividem a importância: embaralhar
`filmes_diretor_antes` pouco custa se `experiencia_da_direcao`, que diz quase o mesmo, continua
intacto.

«falta: mapa de importância, atributo por modelo ← `reports/figuras/final/fig-lf-importancia.png`
e `reports/final/interpretacao/permutacao.csv`»

«falta: atributos que estão entre os cinco primeiros em todos os modelos ←
`reports/final/interpretacao/permutacao_postos.csv`»

**A árvore desenhada.** A árvore de decisão com o hiperparâmetro escolhido, ajustada na base
inteira só para ser lida. A figura mostra os três primeiros níveis, e as regras até o sexto nível
vão em texto. Os valores de distribuidora, gênero, UF e origem do fomento nos cortes são os do
*encoding* pelo alvo, ou seja, a proporção de sucesso da categoria estimada no treino; os
históricos estão em log10 do público.

«falta: a árvore ← `reports/figuras/final/fig-lf-arvore.png` e
`reports/final/interpretacao/arvore_regras.txt`»

**Coeficientes da logística.** Com as colunas padronizadas, o módulo de cada coeficiente é o
efeito de um desvio-padrão do atributo na chance de sucesso, mantidos os outros. Somados por
atributo, eles dão uma segunda ordem de importância, a de um modelo que não vê interação. Onde ela
concorda com a permutação dos modelos de árvore, o sinal é aditivo e simples; onde discorda, as
árvores estão usando interação ou limiar.

«falta: coeficientes contra permutação, e Spearman por modelo ←
`reports/figuras/final/fig-lf-logistica-vs-permutacao.png` e
`reports/final/interpretacao/logistica_vs_permutacao.csv`»

## Custo computacional

Tempo de parede numa máquina só, com ajuste e predição medidos separados, para o melhor pipeline
de cada modelo. O kNN não ajusta nada e paga tudo na predição; os ensembles pagam no ajuste e na
predição proporcionalmente ao número de árvores; a busca aninhada multiplica o custo de ajuste
pelo número de pontos da grade vezes os cinco folds internos.

«falta: tabela de custo por modelo ← `reports/final/custo_modelos.csv`»

«falta: tempo de busca de cada modelo na execução oficial ← `reports/final/resultados.csv`»
