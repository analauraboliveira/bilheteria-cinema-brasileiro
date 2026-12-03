# 5 · Conclusões, limitações e trabalhos futuros

> Dona: Laura · Orçamento: 0,75 página
>
> **Estado: escrita.** O efeito do pré-processamento entrou com os números da ablação da §4.3.

## O que os resultados dizem

**Nenhum modelo vence sozinho.** A floresta tem a maior AUC média nos 10 folds, 0,883, e o
boosting o melhor posto médio, mas seis dos oito modelos — os três ensembles, a logística, a MLP e
o kNN — não se distinguem pelo Nemenyi. O que o teste sustenta é que os ensembles e a logística
superam o naive Bayes e que floresta e boosting superam a árvore isolada (§4.1).

**A ordem sobrevive ao futuro e à troca do alvo, em grupos.** Treinando até 2017 e testando de
2018 em diante, o boosting é o melhor (AUC 0,824), seguido de perto por MLP, bagging, floresta,
kNN e logística, todos a 0,013 dele; árvore e naive Bayes ficam de novo por último, perto de
0,77. O otimismo dos 10 folds, de 0,056 a 0,087 conforme o modelo, é menor que o medido na
Entrega 2, mas é real e atinge todos. Trocando o alvo para P50 ou P90, os três ensembles continuam
nas três primeiras posições e árvore e naive Bayes nas duas últimas, com correlação de Spearman
de 0,88 a 0,95 entre as ordens. A conclusão estável é a de grupos — ensembles no topo, um grupo
intermediário de logística, MLP e kNN, árvore e naive Bayes atrás — e não a de um vencedor; com
diferenças de centésimos e um único teste temporal, a escolha entre floresta e boosting não é
decidida pelos dados. O boosting tem a seu favor o melhor resultado temporal e um quinto do custo
de busca da floresta, e a logística, a sete milésimos da floresta nos 10 folds, custa 4% dela.

**O pré-processamento pesa mais que a escolha do modelo.** Entre a melhor e a pior combinação do
cubo da §4.3, a AUC varia 0,135 na floresta e 0,260 no naive Bayes, contra 0,030 entre o primeiro
e o oitavo colocado nos 10 folds. O fator dominante não é a normalização: é não submeter matriz
não padronizada ao PCA. E o efeito da normalização não se repete fora do kNN. Com o PCA
desligado, os quatro modelos baseados em árvore dão exatamente 0,0000 e o naive Bayes −0,0055,
enquanto a MLP, com 0,0020, fica junto dos invariantes; sobram o kNN, com 0,053, e a logística,
com 0,048. A expectativa herdada da Entrega 2, de que a escala decide para kNN e MLP, vale para
o kNN e para a logística, não para a MLP.

**Todos os modelos se apoiam nos mesmos três atributos.** Distribuidora, gênero e histórico da
distribuidora estão entre os cinco mais importantes por permutação nos oito modelos, e são também
os três maiores coeficientes da logística. O sucesso de público, nesta base, é antes de tudo uma
questão de quem distribui e de que gênero é o filme; os atributos de fomento acrescentam pouco ao
que a distribuidora já diz. Por isso os modelos falham no mesmo lugar: no documentário, com 5,6%
de sucesso, nenhum encontra mais de 10% dos sucessos, contra 64% a 84% na ficção.

## Limitações

**O que a base não tem.** Duração, orçamento e valor do fomento não estão publicados em fonte
aberta; o fomento entra como presença e contagem de contratos, não como dinheiro. Também não há
data de estreia nem salas na primeira semana, e por isso o número de salas, que seria o atributo
mais informativo, ficou de fora: o campo disponível é o máximo atingido durante a carreira, em
parte consequência do sucesso (D6).

**O protocolo principal é otimista.** Os 10 folds misturam anos, e um filme de 2015 pode ser
previsto por um modelo que viu 2019. Os históricos só olham para trás, mas o ambiente de mercado
de um período é compartilhado entre treino e teste. A checagem temporal mede esse otimismo e não o
elimina. Além disso, o hiperparâmetro usado na checagem temporal foi escolhido com todos os anos.

**Os folds não são independentes.** Dois treinos de 10 folds compartilham cerca de 89% dos
filmes, e o teste de Friedman supõe blocos independentes; o valor-p é otimista e resultados perto
do limiar são lidos como indefinidos.

**O alvo é uma convenção.** Sucesso é estar no quartil superior da coorte do ano anterior. O
limiar emprestado de outro ano faz a proporção de sucessos variar de 10,2% em 2020 a 34,9% em
2021, e nada no alvo diz se um filme pequeno superou a expectativa de quem o financiou.

**Documentário.** Quase nenhum documentário é sucesso pelo corte P75, e nenhum dos oito
modelos encontra mais de 10% deles (§4.2). Um único alvo para os dois gêneros favorece o que é comum na
classe positiva.

**Importância não é causa.** A permutação diz em que o modelo se apoia, não o que faz um filme ter
público, e atributos correlacionados dividem a importância entre si.

## Trabalhos futuros

- **Data de estreia e salas na primeira semana** (M7 da Entrega 1). A bilheteria diária da ANCINE
  traria as duas a partir de 2014 e permitiria separar a decisão comercial da estreia do
  desempenho.
- **Validação temporal com janela deslizante** (M3): treinar até o ano *t* e testar em *t* + 1,
  para todo *t*, e ter desvio também no protocolo temporal.
- **Alvo contínuo**: regressão sobre o logaritmo do público (M5) ou sobre a participação do filme
  no público do ano (M8), sem corte arbitrário.
- **Alvo ou modelo por gênero**, para que documentário não seja avaliado pela régua da ficção.
- **Calibração das probabilidades** dos ensembles, se o uso for priorizar uma lista de projetos e
  não só ordená-los.
- **Duração via Wikidata** (M6), assim que o endereço estiver acessível.
