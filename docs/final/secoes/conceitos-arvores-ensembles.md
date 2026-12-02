# Conceitos · Árvore de decisão, ensembles, balanceamento e tratamento de ausentes

> Dona: Laura · Orçamento: parte das páginas de Conceitos
>
> Nada aqui depende da execução final. As faixas de hiperparâmetro citadas são as de
> `src/final/modelos/arvore.py`, `floresta.py`, `bagging.py` e `boosting.py`, e a justificativa
> de cada uma está no dicionário `JUSTIFICATIVA` do próprio módulo.

## Árvore de decisão

A árvore divide a base com uma pergunta por vez sobre um único atributo — "o histórico da
distribuidora passa de 3,9?" — e repete a divisão em cada metade até um critério de parada. Em
cada nó ela escolhe, entre todos os atributos e todos os limiares possíveis, a pergunta que mais
reduz a **impureza** dos dois filhos. As duas medidas vistas em aula são o índice de Gini,
$1 - \sum_k p_k^2$, e a entropia, $-\sum_k p_k \log_2 p_k$, em que $p_k$ é a proporção da classe
$k$ no nó; as duas valem zero num nó puro e são máximas com as classes meio a meio. A escolha é
gulosa: cada corte é o melhor naquele nó, sem olhar adiante, e por isso a árvore encontrada não é
necessariamente a melhor árvore possível.

A previsão de um filme novo é a proporção de sucessos na folha em que ele cai. Daí as duas
propriedades que decidem como a árvore é preparada:

- **Escala não importa.** Um corte compara um atributo com um limiar, e qualquer transformação
  que preserve a ordem dos valores preserva os cortes. Nenhum dos quatro modelos de árvore usa
  normalização, ao contrário do kNN e da MLP.
- **Os cortes são paralelos aos eixos.** O PCA gira os eixos e transforma um corte simples num
  atributo original em combinação de vários componentes. Por isso a redução fica de fora; a
  ablação da §4.3 mede o efeito mesmo assim.

A árvore tem viés baixo e **variância alta**: crescendo sem freio, ela chega a uma folha por
filme e decora o treino, e trocar poucos filmes pode trocar o primeiro corte e a árvore inteira.
Os freios são a profundidade máxima e o número mínimo de filmes por folha; buscamos profundidades
de 2 a 12 e sem limite, e folhas de 1 a 100 filmes. O que a árvore oferece em troca é ser lida:
os primeiros níveis da árvore ajustada são a figura de interpretabilidade da §4.2.

## Ensembles: *bagging*, floresta aleatória e *boosting*

Um ensemble combina muitos modelos fracos ou instáveis num modelo melhor. Os três usados aqui
são feitos de árvores e atacam a fraqueza delas por dois caminhos diferentes.

**Bagging** (*bootstrap aggregating*). Cada árvore é treinada numa reamostra com reposição do
treino, e a previsão é a média das probabilidades. Árvores fundas têm viés baixo; a média mantém
o viés e reduz a variância, tanto mais quanto menos correlacionados forem os erros das árvores.
Cerca de 37% dos filmes ficam de fora de cada reamostra, o que já dá diversidade.

**Floresta aleatória.** Se um atributo é muito melhor que os outros, todas as árvores do bagging
começam por ele e erram juntas. A floresta sorteia, **a cada nó**, um subconjunto dos atributos
que podem ser usados no corte. Cada árvore fica pior sozinha, mas as árvores ficam menos
parecidas e a média melhora. A fração sorteada é o hiperparâmetro central: buscamos a raiz do
número de colunas, 33%, 50% e 75%. Com 100% ela volta a ser o bagging, que tem módulo próprio
justamente para medir quanto do ganho da floresta vem do sorteio de atributos e quanto vem das
reamostras.

**Boosting.** Em vez de árvores independentes, árvores **em sequência**: cada nova árvore é
ajustada ao erro que a soma das anteriores deixou — no *gradient boosting*, ao gradiente da
função de perda — e entra na soma multiplicada pela taxa de aprendizado. Árvores rasas somadas
assim aproximam fronteiras que nenhuma delas desenha sozinha. O boosting ataca o **viés**, e por
isso tende a decorar se somar árvores demais; os freios são a taxa, o tamanho de cada árvore, a
regularização L2 das folhas e a **parada antecipada**, que separa 10% do treino e interrompe a
soma quando a perda nele para de cair. Usamos a versão com histogramas
(`HistGradientBoostingClassifier`), que agrupa cada coluna em até 255 faixas antes de procurar o
corte; o custo de procurar o corte deixa de crescer com o número de valores distintos de cada
coluna.

| modelo | o que reduz | de onde vem a diversidade | busca |
|---|---|---|---|
| árvore | — | — | grade, 216 pontos |
| bagging | variância | reamostra por árvore, e colunas por árvore | grade, 54 pontos |
| floresta | variância | reamostra por árvore e atributos por nó | grade, 48 pontos |
| boosting | viés | cada árvore corrige o erro das anteriores | aleatória, 30 de 288 pontos |

## Balanceamento

Com 25,3% de sucessos, um classificador que responde sempre "fracasso" acerta 74,7% sem ter
aprendido nada. O desbalanceamento afeta pouco a **ordem** dos filmes, que é o que a AUC mede, e
muito a **decisão** com corte em 0,5, que é o que precisão, revocação e F1 medem: o modelo
aprende que, na dúvida, fracasso é a aposta mais segura. Há três formas de reagir, e todas agem
só no treino; o fold de teste nunca é alterado.

- **Subamostragem.** Remove fracassos sorteados até igualar as classes. É simples e barata, mas
  descarta cerca de metade da base.
- **SMOTE.** Cria sucessos sintéticos interpolando entre um sucesso e um de seus vizinhos mais
  próximos. Não descarta dado, mas em espaço com *dummies* gera filmes que não existem; na
  Entrega 2 teve uma vitória e seis derrotas pareadas em AUC.
- **Peso por classe.** Em vez de mudar os dados, muda a conta: cada sucesso pesa cerca de três
  vezes mais na impureza da árvore ou na perda do modelo. Não descarta nem inventa filme, e é o
  balanceamento dos quatro modelos de árvore, que o aceitam diretamente (`class_weight`). Fica
  na busca, e não fixo, porque a AUC pode não mudar com ele.

O reamostrador só pode viver dentro do *pipeline* do `imbalanced-learn`, que o aciona no ajuste e
o pula na predição. Reamostrar a base antes de dividir em folds poria filmes sintéticos ou
duplicados dos mesmos sucessos dos dois lados, e inflaria qualquer métrica.

## Tratamento de ausentes

A literatura distingue três mecanismos: ausência completamente aleatória, aleatória dado o que
se observa, e não aleatória, quando o motivo da falta está ligado ao próprio valor. Nesta base
há um quarto caso, que pesa mais que os outros: a ausência **estrutural**. O histórico de sucesso
da direção falta em 67,9% dos filmes porque a direção nunca tinha lançado filme — o valor não
existe, não foi perdido. Fora dos históricos, nenhum atributo passa de 0,46% de ausência.

Duas estratégias foram testadas na Entrega 2, ambas ajustadas só no treino de cada fold:

- **Mediana e moda.** Numéricas recebem a mediana do treino e categóricas a categoria mais
  frequente. Mediana e não média porque as contagens de fomento têm cauda longa. O custo é tratar
  o estreante como alguém de reputação mediana.
- **Mediana com indicadora.** A mesma imputação, mais uma coluna 0/1 por atributo com ausência,
  e as categóricas ganham a categoria "ausente". A indicadora deixa o modelo ver que o filme é de
  estreante.

Para o kNN as duas empataram em 68 de 72 contextos. Nas árvores a indicadora tem um papel mais
direto: um único corte nela separa estreantes de veteranos, e o corte no valor imputado deixa de
misturar os dois grupos. Por isso os quatro modelos de árvore usam a mediana com indicadora. O
`HistGradientBoostingClassifier` aceitaria ausentes sem tratamento, mandando-os para o lado do
corte que mais reduz a perda; preferimos a mesma preparação nos quatro para que a diferença entre
eles seja do algoritmo, e a indicadora faz explicitamente o que o tratamento nativo faria.
