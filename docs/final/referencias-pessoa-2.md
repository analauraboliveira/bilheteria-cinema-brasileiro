# Referências — Ana Raquel (Pessoa 2)

> Dona: Ana Raquel
> Só o que eu de fato uso nas minhas seções. Cada entrada diz **qual afirmação ela
> sustenta**, porque lista de referência que ninguém cita no texto não vale ponto e
> atrapalha a revisão.

## Métodos

**Cover, T. & Hart, P. (1967).** Nearest neighbor pattern classification. *IEEE
Transactions on Information Theory*, 13(1), 21–27.
→ Conceitos, §C.1. O kNN como método baseado em instância, e o resultado de que a taxa de
erro do vizinho mais próximo é limitada por duas vezes a taxa de Bayes. É o que fundamenta
tratar o kNN como baseline forte e não como modelo ingênuo.

**Rosenblatt, F. (1958).** The perceptron: a probabilistic model for information storage
and organization in the brain. *Psychological Review*, 65(6), 386–408.
→ Conceitos, §C.2. A unidade que a MLP empilha. É a ponte com a Prática 7 da disciplina,
que é o único ponto de contato da ementa com rede neural.

**Rumelhart, D., Hinton, G. & Williams, R. (1986).** Learning representations by
back-propagating errors. *Nature*, 323, 533–536.
→ Conceitos, §C.2. O ajuste dos pesos por propagação do erro, e a necessidade da
não-linearidade entre camadas — sem ela o empilhamento colapsa num Perceptron.

**Aggarwal, C., Hinneburg, A. & Keim, D. (2001).** On the surprising behavior of distance
metrics in high dimensional space. *ICDT*.
→ Conceitos, §C.1. A justificativa de medir Manhattan junto com euclidiana em vez de supor
qual serve: a degradação com a dimensão não é igual para as duas.

## Pré-processamento

**Micci-Barreca, D. (2001).** A preprocessing scheme for high-cardinality categorical
attributes in classification and prediction problems. *ACM SIGKDD Explorations*, 3(1),
27–32.
→ Conceitos, §C.3, e §4.3. O encoding pela média do alvo, que na E2 rendeu +0,0074 de AUC
sobre uma coluna por categoria, e cuja motivação aqui é a alta cardinalidade das
categóricas da base.

**Chawla, N., Bowyer, K., Hall, L. & Kegelmeyer, W. (2002).** SMOTE: Synthetic Minority
Over-sampling Technique. *Journal of Artificial Intelligence Research*, 16, 321–357.
→ §4.3. A síntese de minoria que medimos custar 0,0083 de AUC. Entra como referência do
que foi testado e não serviu, com a explicação de que o desbalanceamento de 25,3% é
moderado e não é o problema que a técnica resolve.

**Lemaître, G., Nogueira, F. & Aridas, C. (2017).** Imbalanced-learn: A Python toolbox to
tackle the curse of imbalanced datasets in machine learning. *JMLR*, 18(17), 1–5.
→ Conceitos, §C.3. O pipeline usado, e a razão de ser ele: é o que aplica o reamostrador
apenas no ajuste. Reamostrar o conjunto de teste mudaria a prevalência contra a qual a
métrica é calculada.

## Protocolo e comparação

**Kohavi, R. (1995).** A study of cross-validation and bootstrap for accuracy estimation
and model selection. *IJCAI*.
→ §4.1. A validação cruzada estratificada como estimador, e o compromisso entre viés e
variância na escolha do número de folds — que é exatamente o que vimos ao passar de 5 para
10 folds e o desvio típico subir de 0,0142 para 0,0300.

**Cawley, G. & Talbot, N. (2010).** On over-fitting in model selection and subsequent
selection bias in performance evaluation. *JMLR*, 11, 2079–2107.
→ §4.1 e seção 3 do notebook. Por que a busca de hiperparâmetro roda dentro do fold de
treino. Sem aninhamento, a métrica reportada é a de um modelo escolhido olhando para a
própria prova, e o viés é da ordem do efeito que queremos medir.

**Bergstra, J. & Bengio, Y. (2012).** Random search for hyper-parameter optimization.
*JMLR*, 13, 281–305.
→ Conceitos, §C.2. A justificativa da busca aleatória na MLP, e ela não é só orçamento:
quando poucos eixos dominam o resultado, a busca aleatória cobre melhor a faixa de cada
eixo que uma grade do mesmo tamanho, porque a grade repete valores dos eixos irrelevantes.

**Friedman, M. (1937).** The use of ranks to avoid the assumption of normality implicit in
the analysis of variance. *Journal of the American Statistical Association*, 32(200),
675–701.
→ §4.1. O teste aplicado sobre os postos dos oito modelos em cada fold.

**Nemenyi, P. (1963).** *Distribution-free multiple comparisons*. Tese de doutorado,
Princeton University.
→ §4.1. O pós-teste e a diferença crítica, que para oito modelos em dez folds dá 3,320.

**Demšar, J. (2006).** Statistical comparisons of classifiers over multiple data sets.
*JMLR*, 7, 1–30.
→ §4.1. O protocolo Friedman + Nemenyi na forma em que o usamos, e a tabela de valores
críticos contra a qual o nosso cálculo é conferido em `src/analisar_final.py`.

**Dietterich, T. (1998).** Approximate statistical tests for comparing supervised
classification learning algorithms. *Neural Computation*, 10(7), 1895–1923.
→ §4.1 e §4.4, **a ressalva**. Os folds de uma validação cruzada não são blocos
independentes: dois folds em dez compartilham cerca de 90% do treino. A variância entre
folds é subestimada e o teste é otimista. É a referência que nos autoriza a usar o teste e
a dizer o que ele assume.

## Teoria

**Abu-Mostafa, Y., Magdon-Ismail, M. & Lin, H.-T. (2012).** *Learning from Data*. AMLBook.
→ §4.4 e apresentação. O bloco de generalização das aulas 14 a 18: o erro fora da amostra
fica perto do erro dentro dela mais um termo que cresce com o tamanho do espaço de
hipóteses. É a justificativa teórica do protocolo inteiro, e é o que torna explicável por
que testar 144 combinações, depois 8 modelos, depois 208 pontos de grade sobre os mesmos
2.590 filmes exige validação aninhada e regra de empate.

## Ferramenta

**Pedregosa, F. et al. (2011).** Scikit-learn: Machine learning in Python. *JMLR*, 12,
2825–2830.
→ Implementação de todos os modelos, métricas e da validação cruzada. A versão exata usada
em cada rodada fica gravada em `reports/*/ambiente.json`, porque entre a rodada oficial da
E2 e a desta máquina a versão mudou e isso moveu uma comparação pareada.

## Dados

**ANCINE — Agência Nacional do Cinema.** Listagem de filmes brasileiros lançados em salas,
1995–2024. Dados abertos.
→ Base do trabalho. A origem, o recorte e a licença estão detalhados na §1 do relatório da
Entrega 1, que é de onde esta entrega herda a base.
