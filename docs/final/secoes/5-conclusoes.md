# 5 · Conclusões, limitações e trabalhos futuros

> Dona: Laura · Orçamento: 0,75 página
>
> **Estado: esqueleto.** As limitações e os trabalhos futuros não dependem da execução final
> e estão escritos. As conclusões dependem da §4.1 e da §4.4, e cada lacuna é marcada com
> `«falta: … ← origem»`.

## O que os resultados dizem

«falta: modelo de maior AUC e o grupo que empata com ele pela regra de empate e pelo pós-teste ←
§4.1, `reports/final/analise/`»

«falta: se a ordem dos modelos se mantém na validação temporal e nos cortes P50 e P90 ←
§4.2, `reports/final/robustez/`»

«falta: quanto do resultado é do pré-processamento, e se o efeito da normalização se repete fora
do kNN e da MLP ← §4.3»

«falta: os atributos em que todos os modelos se apoiam ← §4.2, `reports/final/interpretacao/`»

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

**Documentário.** Quase nenhum documentário é sucesso pelo corte P75, e na Entrega 2 o melhor
modelo encontrava 11,8% deles. Um único alvo para os dois gêneros favorece o que é comum na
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
