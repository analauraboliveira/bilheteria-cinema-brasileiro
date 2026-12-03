# 4.2 · Visualizações; robustez, interpretabilidade e custo

> Dona: Laura · Orçamento: parte das páginas da §4
>
> As figuras e tabelas saem de `src/figuras_final.py`, `src/robustez_final.py` e
> `src/interpretar_final.py`, que leem `reports/final/` da execução oficial; o custo sai de
> `reports/final/resultados.csv`.

## Curvas ROC e matrizes de confusão médias

A curva ROC mostra, para cada corte possível da probabilidade prevista, a fração de sucessos
encontrados contra a fração de fracassos chamados de sucesso. A curva de cada modelo é a média
vertical das dez curvas de fold, interpolada numa grade comum, com a faixa de um desvio entre
folds; a AUC da legenda é a média das AUC de fold, a mesma da tabela da §4.1.

![Curvas ROC médias](../../../reports/figuras/final/fig-lf-roc.png)

As curvas de cada fold, uma figura por modelo, estão em `fig-lf-roc-folds.png`.

O que ler na figura é onde as curvas se separam. Duas curvas com a mesma AUC podem se cruzar: uma
acerta mais no começo, entre os filmes de maior probabilidade, a outra no meio. Para quem decide
fomento, o começo da curva é o que importa, porque é ali que estão os filmes que o modelo
apontaria com mais confiança.

As curvas se separam no começo e se juntam depois. Com 5% de falsos positivos, os três ensembles
encontram 54% dos sucessos, a logística e o kNN 52%, a árvore 49% e o naive Bayes 44%; com 10%, os
ensembles chegam a 71%, a logística a 69% e o naive Bayes a 62%. Com 20% de falsos positivos a
logística (81,2%) já alcança os ensembles, e de 30% em diante as oito curvas ficam a menos de cinco
pontos uma da outra. A floresta, de maior AUC média, não domina a curva inteira: o boosting fica
igual ou um pouco acima dela em todos esses pontos. A vantagem dos ensembles está no trecho que
interessa a quem decide fomento, os filmes apontados com mais confiança, e o naive Bayes é o mais
fraco justamente ali.

A matriz de confusão média é a média das contagens dos dez folds de teste, cerca de 259 filmes
cada, com o corte em 0,5. Ao lado da contagem vai a proporção da linha: na linha dos sucessos, ela
é a revocação.

![Matrizes de confusão médias](../../../reports/figuras/final/fig-lf-matrizes.png)

| modelo | VN | FP | FN | VP | especificidade | revocação | precisão |
|---|---:|---:|---:|---:|---:|---:|---:|
| naive Bayes | 164,6 | 29,0 | 17,9 | 47,5 | 0,850 | 0,726 | 0,621 |
| boosting | 171,5 | 22,1 | 19,0 | 46,4 | 0,886 | 0,709 | 0,677 |
| floresta | 171,6 | 22,0 | 19,2 | 46,2 | 0,886 | 0,706 | 0,677 |
| logística | 170,9 | 22,7 | 19,5 | 45,9 | 0,883 | 0,702 | 0,669 |
| bagging | 175,1 | 18,5 | 20,1 | 45,3 | 0,904 | 0,693 | 0,710 |
| MLP | 174,9 | 18,7 | 22,2 | 43,2 | 0,903 | 0,661 | 0,698 |
| árvore | 172,5 | 21,1 | 22,3 | 43,1 | 0,891 | 0,659 | 0,671 |
| kNN | 174,7 | 18,9 | 24,6 | 40,8 | 0,902 | 0,624 | 0,683 |

O naive Bayes tem a maior revocação, 72,6%, e paga por ela com 29 falsos positivos por fold, de
seis a dez a mais que os outros; é o modelo de menor precisão. Boosting, floresta e logística
encontram cerca de 70% dos sucessos com 22 falsos positivos. O bagging troca um ponto e meio de
revocação por quatro falsos positivos a menos e tem a maior precisão, 71,0%. O kNN e a MLP são os
mais conservadores no corte de 0,5: poucos falsos positivos, mas deixam passar 22 a 25 sucessos
por fold. Como a ordem pela AUC não depende do corte e a matriz depende, essas diferenças dizem
mais sobre a calibração de cada modelo do que sobre a capacidade de ordenar os filmes.

## Robustez

As três checagens da Entrega 2 foram repetidas para o melhor pipeline de cada modelo, com o
hiperparâmetro escolhido na execução oficial.

**Validação temporal.** Treino com os filmes até 2017 e teste com os 1.068 filmes de 2018 em
diante, a validação que a Entrega 1 defendeu (D11). Na Entrega 2 ela separou combinações que
empatavam em validação cruzada: o baseline caiu de 0,827 para 0,588 de AUC, a melhor combinação
de 0,853 para 0,793. A pergunta aqui é se a ordem dos oito modelos nos 10 folds sobrevive ao
futuro.

![AUC nos 10 folds contra AUC temporal](../../../reports/figuras/final/fig-lf-robustez-temporal.png)

| modelo | AUC temporal | AUC nos 10 folds | otimismo | revocação temporal |
|---|---:|---:|---:|---:|
| boosting | 0,824 | 0,882 | 0,058 | 0,555 |
| MLP | 0,816 | 0,877 | 0,060 | 0,318 |
| bagging | 0,815 | 0,883 | 0,067 | 0,460 |
| floresta | 0,815 | 0,884 | 0,069 | 0,500 |
| kNN | 0,815 | 0,871 | 0,056 | 0,358 |
| logística | 0,811 | 0,877 | 0,066 | 0,518 |
| árvore | 0,774 | 0,861 | 0,087 | 0,449 |
| naive Bayes | 0,772 | 0,853 | 0,081 | 0,617 |

Os oito ficam abaixo da diagonal: os 10 folds superestimam a AUC em 0,056 a 0,087, menos que os
0,137 de otimismo médio da Entrega 2. O boosting é o melhor no futuro, com 0,824, mas seis modelos
cabem em 0,013 de AUC, num único conjunto de teste e sem desvio para dizer se a diferença é
real. O que sobrevive é a separação em dois grupos: árvore e naive Bayes, os dois excluídos do
empate na §4.1, caem mais e ficam quase quatro pontos abaixo do sexto colocado. A correlação de Spearman entre
a ordem temporal e a dos 10 folds é 0,71 (p = 0,047). A revocação no corte de 0,5 varia muito mais
que a AUC: a MLP e o kNN encontram só um terço dos sucessos de 2018 em diante.

O teste temporal inclui 2020, em que só 10,2% dos filmes são sucesso porque o limiar vem de 2019,
e 2021, com 34,9%. A prevalência do teste fica registrada em `temporal.csv` para que a queda de
AUC não seja confundida com essa mudança de proporção.

**Troca do corte do alvo.** O mesmo pipeline, nos mesmos 10 folds, com o alvo em P50 e P90 do ano
anterior. Uma conclusão que só vale em P75 é efeito da definição de sucesso, não do modelo.

![AUC por corte do alvo](../../../reports/figuras/final/fig-lf-robustez-limiar.png)

| modelo | P50 | P75 | P90 |
|---|---:|---:|---:|
| floresta | 0,826 | 0,884 | 0,909 |
| bagging | 0,825 | 0,883 | 0,910 |
| boosting | 0,828 | 0,882 | 0,908 |
| logística | 0,812 | 0,877 | 0,896 |
| MLP | 0,812 | 0,877 | 0,891 |
| kNN | 0,802 | 0,871 | 0,894 |
| árvore | 0,793 | 0,861 | 0,883 |
| naive Bayes | 0,781 | 0,853 | 0,871 |

A prevalência vai de 49,3% em P50 a 25,3% em P75 e 10,5% em P90, e a AUC de todos sobe com o
corte: separar os poucos filmes muito acima da mediana é mais fácil que separar a metade de cima
da de baixo. A ordem quase não muda. Os três ensembles ocupam as três primeiras posições nos três
cortes, trocando de lugar entre si por menos de 0,003; árvore e naive Bayes são sempre os dois
últimos. A correlação de Spearman entre as ordens é 0,93 entre P50 e P75 (p = 0,001), 0,88 entre
P50 e P90 (p = 0,004) e 0,95 entre P75 e P90 (p < 0,001).

Com oito modelos a correlação de Spearman tem pouco poder; o valor-p sai junto, e uma correlação
alta sem significância é lida como ausência de evidência de mudança, não como prova de
estabilidade.

**Ficção e documentário.** Cada filme é previsto pelo modelo do fold em que ele foi teste, e o
acerto é medido separadamente nos dois gêneros. Na Entrega 2 a melhor combinação encontrava 82,6%
dos sucessos de ficção e só 11,8% dos de documentário.

![Acerto por gênero](../../../reports/figuras/final/fig-lf-robustez-genero.png)

Na ficção, 1.627 filmes com 35,6% de sucesso, a AUC vai de 0,832 (naive Bayes) a 0,867
(bagging), e a revocação de 63,7% (kNN) a 84,3% (logística). No documentário, 908 filmes com 5,6%
de sucesso, nenhum modelo encontra mais de 10%: a logística acerta 9,8% e o naive Bayes 7,8%;
bagging, floresta, kNN e MLP, 2,0%, um filme em cada cinquenta. A AUC no documentário, de 0,631 a
0,732, mostra que os modelos ainda ordenam os documentários um pouco melhor que o acaso, mas
quase nunca os colocam acima de 0,5. A fraqueza da Entrega 2 não é do kNN: ela se repete nos oito
modelos, para os quais o gênero é o primeiro ou o segundo atributo mais importante (abaixo).

## Interpretabilidade

**Importância por permutação.** Em cada fold externo, o modelo ajustado no treino é avaliado no
teste com os valores de um atributo embaralhados entre os filmes; a queda de AUC é a dependência
do modelo naquele atributo. A conta é feita nas 18 colunas originais, então distribuidora conta
uma vez, tenha virado uma coluna ou oitenta, e vale igual para os oito modelos, inclusive kNN e
MLP, que não têm importância própria. Atributos correlacionados dividem a importância: embaralhar
`filmes_diretor_antes` pouco custa se `experiencia_da_direcao`, que diz quase o mesmo, continua
intacto.

![Importância por permutação](../../../reports/figuras/final/fig-lf-importancia.png)

Distribuidora e gênero são os dois primeiros em todos os modelos; distribuidora é o primeiro em
sete e o segundo no naive Bayes. Embaralhar a distribuidora custa de 0,029 (naive Bayes) a 0,156
(árvore) de AUC. O histórico da distribuidora é terceiro ou quarto em todos, e esses três são os
únicos entre os cinco primeiros nos oito. Ano e histórico do diretor vêm em seguida na maioria; a
exceção é o naive Bayes, para quem o ano não importa (14.º) e UF importa (4.º). Os atributos de
fomento — recebeu incentivo, recebeu FSA, projetos de incentivo — e o porte da distribuidora custam
menos de 0,002 em quase todos os modelos; o que eles informam está, ao menos em parte, na
distribuidora e na origem do fomento, e a permutação divide a importância entre atributos
correlacionados. A árvore é a mais concentrada, com 0,156 só na distribuidora, e os ensembles espalham
a dependência por mais atributos.

**A árvore desenhada.** A árvore de decisão com o hiperparâmetro escolhido, ajustada na base
inteira só para ser lida. A figura mostra os três primeiros níveis, e as regras até o sexto nível
vão em texto. Os valores de distribuidora, gênero, UF e origem do fomento nos cortes são os do
*encoding* pelo alvo, ou seja, a proporção de sucesso da categoria estimada no treino; os
históricos estão em log10 do público.

![Árvore de decisão](../../../reports/figuras/final/fig-lf-arvore.png)

A árvore escolhida tem profundidade máxima 10 e pelo menos 50 filmes por folha. O primeiro corte é
a distribuidora: 76% dos filmes têm distribuidora com proporção de sucesso estimada até 0,44, e
entre eles só 11% são sucesso. Do outro lado, 70% são sucesso, e o corte seguinte é o gênero: o grupo de
gênero com proporção de sucesso até 0,21, na prática o documentário, vai para fracasso mesmo com
distribuidora forte (2,1% dos filmes, 15% de sucesso). Os ramos de sucesso passam pelo histórico do diretor e da produtora; o nó mais puro, com
92% de sucesso, reúne as distribuidoras de proporção acima de 0,71 com diretor de histórico alto.
Do lado das distribuidoras fracas, a origem do fomento e o número de filmes que a distribuidora já
lançou separam os poucos sucessos.

**Coeficientes da logística.** Com as colunas padronizadas, o módulo de cada coeficiente é o
efeito de um desvio-padrão do atributo na chance de sucesso, mantidos os outros. Somados por
atributo, eles dão uma segunda ordem de importância, a de um modelo que não vê interação. Onde ela
concorda com a permutação dos modelos de árvore, o sinal é aditivo e simples; onde discorda, as
árvores estão usando interação ou limiar.

![Coeficientes da logística contra permutação](../../../reports/figuras/final/fig-lf-logistica-vs-permutacao.png)

| modelo | Spearman com os coeficientes | p | comuns entre os 5 primeiros |
|---|---:|---:|---:|
| logística | 0,96 | < 0,001 | 4 |
| MLP | 0,95 | < 0,001 | 4 |
| boosting | 0,79 | < 0,001 | 4 |
| floresta | 0,74 | < 0,001 | 4 |
| bagging | 0,71 | 0,001 | 4 |
| árvore | 0,69 | 0,002 | 4 |
| kNN | 0,64 | 0,004 | 4 |
| naive Bayes | 0,49 | 0,038 | 4 |

Os quatro maiores coeficientes, somados por atributo, são distribuidora (0,66), gênero (0,59),
histórico da distribuidora (0,41) e ano (0,29), a mesma ordem da permutação média. Em todos os
modelos, quatro dos cinco primeiros atributos coincidem com os cinco da logística. A concordância
cai nos modelos de árvore e cai mais no kNN e no naive Bayes, e a diferença está nos atributos de
importância pequena: a experiência da direção tem coeficiente de 0,21, o sexto maior, e quase
nenhuma importância fora da logística. O sinal principal é aditivo e os modelos concordam sobre
ele; o que as árvores fazem de diferente está na cauda, em interação e limiar com atributos que
pesam pouco.

## Custo computacional

Tempo de parede numa máquina só, com ajuste e predição medidos separados, para o melhor pipeline
de cada modelo. O kNN não ajusta nada e paga tudo na predição; os ensembles pagam no ajuste e na
predição proporcionalmente ao número de árvores; a busca aninhada multiplica o custo de ajuste
pelo número de pontos da grade vezes os cinco folds internos.

| modelo | busca (s) | ajuste final (s) | predição (s) |
|---|---:|---:|---:|
| naive Bayes | 17,3 | 0,24 | 0,17 |
| logística | 35,4 | 0,37 | 0,22 |
| árvore | 142,1 | 0,19 | 0,11 |
| boosting | 181,6 | 1,50 | 0,18 |
| MLP | 193,9 | 2,14 | 0,10 |
| kNN | 215,6 | 0,22 | 0,29 |
| floresta | 860,7 | 5,27 | 0,36 |
| bagging | 1.177,5 | 8,24 | 0,52 |

Tempos somados nos 10 folds externos. A busca inteira levou cerca de 47 minutos, e floresta e
bagging respondem por 72% dela. O boosting, que empata com a floresta em AUC e é o melhor no teste
temporal, custa um quinto da busca da floresta e menos de um terço do ajuste, porque a busca dele
sorteia 30 pontos em vez de percorrer a grade e o boosting por histogramas acelera cada ajuste. A logística, a
sete milésimos de AUC da floresta, custa 4% da busca dela. A predição não pesa em nenhum: menos de
um segundo para os cerca de 2.600 filmes. O gráfico de custo contra AUC está em
`reports/final/fig-al-custo.png`.
