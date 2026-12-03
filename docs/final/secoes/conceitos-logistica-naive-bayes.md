# Conceitos: Regressão Logística e Naive Bayes

> Dona: Pessoa 1 — Ana Laura

## Regressão Logística

Embora tenha "regressão" no nome, a regressão logística é um método de **classificação**. Ela combina os atributos de entrada e transforma a combinação linear em uma probabilidade entre 0 e 1 pela função sigmoide. No projeto, a saída indica a chance de um filme superar o público do percentil 75 do ano anterior.

A escolha da regressão logística ajuda a verificar quanto do fenômeno pode ser explicado por uma fronteira linear. O parâmetro **C** controla a força da regularização: quanto menor o C, maior a penalização de coeficientes elevados. A penalização **L1** pode zerar alguns coeficientes, enquanto a **L2** tende a reduzi-los sem obrigá-los a zero. Também comparamos o ajuste com e sem **class_weight='balanced'**, porque a classe de sucesso corresponde a aproximadamente 25,3% da base.

Os coeficientes são úteis para a interpretabilidade, mas precisam ser analisados considerando as transformações e a escala de cada atributo. Eles mostram associações do modelo, não relações causais.

## Naive Bayes

O Naive Bayes aplica a regra de Bayes assumindo, de modo simplificador, independência condicional entre os atributos dada a classe. O GaussianNB modela a distribuição de cada atributo numérico por uma distribuição normal em cada classe. Essa hipótese é forte para dados de bilheteria, por isso incluímos a comparação **com e sem transformação por quantis**, que aproxima as distribuições marginais de uma normal.

Outro parâmetro é o **var_smoothing**, que adiciona um termo de estabilização às variâncias e evita problemas numéricos em colunas com pouca variação. São testados sete valores entre 1e-12 e 1e-6.

## Por que não usamos Regressão Linear?

A variável-alvo é binária (sucesso ou não), portanto não buscamos prever um valor contínuo de público. A regressão linear não é o classificador apropriado neste protocolo.

## Comparação esperada

A regressão logística é um baseline linear e interpretável. O Naive Bayes costuma ser computacionalmente simples, mas pode sofrer quando as relações entre atributos violam a hipótese de independência. **A comparação real depende dos resultados dos dez folds; não antecipamos qual venceu.** A seleção de hiperparâmetros acontece dentro de cada treino externo, sem olhar os filmes do teste correspondente.
