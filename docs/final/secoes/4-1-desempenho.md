# 4.1 · Desempenho dos modelos

> Dona: Ana Raquel · Orçamento: parte das páginas da §4
>
> **Estado: escrita.** Todos os números desta seção saem de `src/analisar_final.py` e dos
> CSV em `reports/final/`; nenhum foi digitado à mão. Os arquivos de origem estão citados
> em cada subseção.

## O que esta seção responde

Qual dos oito modelos prevê melhor o sucesso de bilheteria com os atributos disponíveis
antes da estreia, e quais deles não podem ser distinguidos entre si com os dados que temos.
A segunda metade da pergunta é tão importante quanto a primeira: com 10 folds sobre 2.590
filmes, uma diferença pequena de AUC não é evidência de nada, e dizer qual é o melhor sem
dizer quem empata com ele seria afirmar mais do que a medição sustenta.

## Protocolo, em uma frase

Validação cruzada estratificada em 10 folds, semente 42, partição única compartilhada por
todos os modelos e gravada em `reports/final/folds.csv`; busca de hiperparâmetro aninhada,
dentro do fold de treino; critério de seleção, a área sob a curva ROC. Todos os oito modelos
veem exatamente os mesmos folds, o que torna as comparações pareadas.

## A tabela

Oito modelos por seis métricas, cada célula como média ± desvio-padrão sobre os 10 folds.
A métrica principal é a AUC; `average_precision` acompanha porque com 25,3% de positivos a
precisão média é mais sensível ao que acontece na classe minoritária; acurácia aparece por
exigência do enunciado e **não** é critério de decisão — um classificador que diga "fracasso"
sempre acerta 74,7% e não serve para nada.

Fonte: `reports/final/modelos.csv`.

| # | modelo | AUC | precisão média | F1 | revocação | precisão | acurácia |
|---|---|---|---|---|---|---|---|
| 1 | floresta | 0,8833 ± 0,0201 | 0,7517 ± 0,0397 | 0,6901 ± 0,0347 | 0,7063 ± 0,0937 | 0,6900 ± 0,0761 | 0,8409 ± 0,0189 |
| 2 | boosting | 0,8827 ± 0,0211 | 0,7543 ± 0,0350 | 0,6926 ± 0,0333 | 0,7094 ± 0,0883 | 0,6914 ± 0,0823 | 0,8413 ± 0,0225 |
| 3 | bagging | 0,8812 ± 0,0226 | 0,7537 ± 0,0418 | 0,7009 ± 0,0374 | 0,6925 ± 0,0602 | 0,7155 ± 0,0638 | 0,8510 ± 0,0194 |
| 4 | logística | 0,8763 ± 0,0203 | 0,7380 ± 0,0467 | 0,6850 ± 0,0244 | 0,7019 ± 0,0848 | 0,6837 ± 0,0791 | 0,8371 ± 0,0218 |
| 5 | MLP | 0,8760 ± 0,0204 | 0,7390 ± 0,0386 | 0,6786 ± 0,0419 | 0,6603 ± 0,0835 | 0,7130 ± 0,0875 | 0,8421 ± 0,0273 |
| 6 | kNN | 0,8714 ± 0,0298 | 0,7151 ± 0,0540 | 0,6523 ± 0,0473 | 0,6239 ± 0,0977 | 0,7089 ± 0,1083 | 0,8320 ± 0,0326 |
| 7 | árvore | 0,8637 ± 0,0228 | 0,6989 ± 0,0403 | 0,6640 ± 0,0359 | 0,6590 ± 0,0854 | 0,6827 ± 0,0773 | 0,8324 ± 0,0199 |
| 8 | naive bayes | 0,8534 ± 0,0306 | 0,6796 ± 0,0761 | 0,6697 ± 0,0416 | 0,7264 ± 0,0474 | 0,6224 ± 0,0453 | 0,8189 ± 0,0249 |

A coluna que importa ler primeiro não é a da média, é a do desvio. Ela diz quanto o
resultado muda só por mudar a partição, e é a régua contra a qual toda diferença é julgada.
E a leitura que ela impõe aqui é desconfortável para quem queria um pódio: **a distância
entre o primeiro e o oitavo colocado, 0,0299 em AUC, é menor que o desvio-padrão do próprio
oitavo colocado, 0,0306.** Os oito modelos cabem dentro do ruído de um deles.

Vale registrar duas leituras laterais da tabela, porque elas reaparecem na §4.4. A acurácia
mais alta é do bagging, que é o terceiro em AUC — mais uma razão para não decidir por ela. E
o naive bayes, último em AUC e em precisão, é **o primeiro em revocação**, com 0,7264: ele
não é um modelo ruim, é um modelo que erra para o outro lado, chutando sucesso com mais
frequência que os demais. Dizer apenas que ele ficou em oitavo esconde isso.

## Quem vence, e quem empata com quem vence

A maior AUC média é a da **floresta**, 0,8833. Mas o melhor posto médio sobre os 10 folds é
do **boosting**, 2,7 contra 2,8 da floresta: a floresta ganha na média e o boosting ganha na
contagem de folds. Essa inversão, sozinha, já é o resultado principal desta seção — as duas
réguas mais naturais discordam sobre quem é o primeiro, e a diferença entre eles, 0,0006 em
AUC, é trinta vezes menor que o desvio de qualquer um dos dois.

A regra de empate usada aqui é o pós-teste de Nemenyi: **dois modelos empatam quando a
distância entre os postos médios deles não chega à diferença crítica.** Está implementada em
`empate_pelo_posteste`, em `src/analisar_final.py`, e a coluna `empata_com_o_melhor` do
`modelos.csv` sai de lá.

Por essa régua, **seis dos oito modelos empatam com o melhor** — floresta, boosting, bagging,
logística, MLP e kNN. Ficam de fora a árvore e o naive bayes.

**Por que não a regra da Entrega 2.** Na E2 o empate era "a diferença entre as médias é menor
que o maior dos dois desvios", e essa regra, aplicada a estes dados, declara que **os oito
modelos empatam entre si** — inclusive o naive bayes, cuja diferença para a floresta, 0,0299,
é menor que o desvio dele, 0,0306. A regra está errada aqui, e dá para mostrar por quê sem
recorrer a teoria: o naive bayes **perde da floresta nos 10 folds, sem exceção**. A coluna
`derrotas_para_o_melhor` registra isso. O que a regra antiga mede é o desvio de cada modelo
isoladamente, e o que a comparação pede é o desvio da *diferença* entre eles: como os dois
veem os mesmos folds, um fold difícil é difícil para ambos, e a diferença é muito mais
estável que qualquer um dos dois níveis. Ignorar o pareamento infla a régua até o ponto em
que nada se separa de nada. A regra da E2 continua em `src/e2/analise.py`, intocada, porque
é ela que reproduz os resultados daquela entrega; esta seção não a usa.

Uma ressalva sobre a coluna `derrotas_para_o_melhor`: ela conta derrotas para o modelo de
maior AUC *média*, que é a floresta, e por isso a floresta aparece com zero por construção.
O número a ler é o dos outros sete.

## Teste estatístico

O enunciado não pede teste de hipótese. Fazemos o teste porque com oito modelos comparados
sobre os mesmos folds o risco de multiplicidade é real, e porque a pergunta "esta diferença é
significativa" tem resposta estabelecida para este desenho.

Teste de Friedman sobre os postos dos oito modelos em cada fold, seguido do pós-teste de
Nemenyi. Fonte: `reports/final/friedman.csv` e `reports/final/nemenyi.csv`.

O Friedman **rejeita** a hipótese de que os oito modelos são equivalentes: estatística
36,03 com 7 graus de liberdade, p = 7,1 × 10⁻⁶. Ou seja, há diferença em algum lugar entre
os oito. O Nemenyi é quem diz onde.

A diferença crítica para oito modelos em dez folds é **3,320** postos — calculada em
`src/analisar_final.py` e conferida contra a tabela publicada por Demšar. Dos 28 pares
possíveis, o Nemenyi separa **sete**, e todos os sete envolvem a árvore ou o naive bayes:

| par | distância entre postos |
|---|---|
| boosting × naive bayes | 5,0 |
| floresta × naive bayes | 4,9 |
| bagging × naive bayes | 4,4 |
| logística × naive bayes | 3,6 |
| MLP × naive bayes | 3,6 |
| boosting × árvore | 3,6 |
| floresta × árvore | 3,5 |

Nenhum par entre os seis primeiros colocados é separado. Em grupos de modelos que o teste
não consegue distinguir entre si, o resultado são três faixas sobrepostas:

- boosting, floresta, bagging, logística, MLP, kNN
- bagging, logística, MLP, kNN, árvore
- kNN, árvore, naive bayes

A sobreposição é o resultado, não um defeito da apresentação: o kNN aparece nas três faixas,
e o bagging, a logística e a MLP aparecem em duas. O que o teste autoriza a afirmar é
estreito — que os três ensembles e a logística são melhores que o naive bayes, e que os dois
melhores ensembles são melhores que a árvore isolada. Nada além disso.

Quatro dos sete pares separados têm distância entre 3,5 e 3,6, contra uma diferença crítica
de 3,320. É uma margem de menos de 10%, e a ressalva abaixo é o motivo de não tratá-los
como equivalentes aos dois pares de distância 4,9 e 5,0.

**A ressalva que acompanha o teste.** O Friedman trata os folds como blocos independentes. Os
nossos não são: dois folds de uma validação cruzada em 10 partes compartilham cerca de 90%
dos exemplos de treino. A consequência conhecida é que a variância entre folds é subestimada
e o teste é otimista — rejeita mais do que deveria. Mantemos o teste porque ele é o padrão da
área para este desenho, e registramos o limite porque ele é real. Na prática, as duas
separações da árvore e as duas separações do naive bayes por margem estreita devem ser lidas
como sugestivas; as de distância 4,4 para cima sobrevivem com folga a qualquer correção
plausível desse otimismo.

## Figuras

![Dispersão por fold](../../../reports/figuras/final/fig-al-modelos.png)

![Diagrama de diferença crítica](../../../reports/figuras/final/fig-al-diferenca-critica.png)

A primeira existe para mostrar a sobreposição que a tabela de médias esconde. A segunda
mostra os grupos indistinguíveis como faixas, que é a forma honesta de apresentar o
resultado de um pós-teste com oito modelos.

## O que esta seção não decide

Dois pontos ficam explicitamente em aberto aqui, cada um com o seu dono.

O **custo** não entra no ranking acima. A floresta e o boosting empatam em acerto com a
logística, que é ordens de grandeza mais barata de treinar e é o único dos três que entrega
coeficientes legíveis. Essa comparação está em `reports/figuras/final/fig-al-custo.png` e é a §4.4
que a discute.

A **estabilidade do ranking** não é testada aqui. O que medimos é desempenho sob uma partição
aleatória, e a validação aleatória é otimista frente a uma partição por ano. A Entrega 2
mediu esse otimismo sobre doze combinações de pré-processamento e achou **0,137 em média**,
variando de 0,049 a 0,239 conforme a combinação; o valor de 0,087 que circula nos documentos
do projeto é da Entrega 1, de outro desenho, e não deve ser usado aqui. Como o alvo é definido pelo P75 do ano anterior, a possibilidade de o
vencedor aqui não ser o vencedor sob validação temporal é concreta. É a §5 que confronta os
dois.

## Ligação com o resto do relatório

A §4.3 toma estes vencedores e pergunta de quanto do resultado o pré-processamento é
responsável, modelo a modelo. Ela entra com uma expectativa já plantada por esta seção: a
amplitude entre o melhor e o pior dos oito modelos é 0,0299, e na Entrega 2 a amplitude entre
as melhores e as piores escolhas de pré-processamento, com o kNN fixo, foi **0,122** — quatro
vezes maior. Se isso se confirmar sobre os oito modelos, a conclusão do trabalho é que a
escolha de pré-processamento pesa mais que a escolha de algoritmo, e a §4.4 é onde ela é
defendida.
