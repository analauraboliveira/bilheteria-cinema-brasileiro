# 4.3 · Efeito do pré-processamento

> Dona: Ana Raquel · Orçamento: parte das páginas da §4

## O que esta seção responde

Quais técnicas de pré-processamento tiveram maior impacto no desempenho. A resposta curta é
que **depende do modelo**, e a seção existe para mostrar de quanto depende, com uma medição
que separa o efeito de cada etapa do efeito da conversa entre elas.

## Por que a resposta não pode ser um número só

A Entrega 2 mediu o pré-processamento com o modelo fixo: 144 combinações, kNN com sete
vizinhos. O resultado foi que o pré-processamento move a AUC em **0,122** entre a melhor e a
pior combinação, com o mesmo modelo nos dois extremos. O número é grande e é verdadeiro —
para um método baseado em distância.

Nada nele autoriza a estendê-lo aos outros sete modelos. Uma árvore de decisão escolhe
limiar numa coluna de cada vez e é invariante a transformação monótona de escala; esperar
que a padronização lhe renda os mesmos 0,0405 que rendeu ao kNN seria ignorar como o
algoritmo funciona. Responder "qual técnica teve maior impacto" com uma média sobre os oito
modelos produziria um número que não descreve nenhum deles.

## O desenho: fatorial, 2⁴, por modelo

Quatro fatores binários, cada um ligado ou desligado:

| fator | desligado (referência) | ligado |
|---|---|---|
| escala | sem normalização | padronização |
| encoding | uma coluna por categoria | média do alvo na categoria |
| seleção | sem redução | componentes principais |
| balanceamento | sem correção | descarte de maioria |

As quatro combinações desligadas formam a célula de referência, que é exatamente o baseline
da Entrega 2. São **16 células por modelo**, e todas as 16 são medidas — não é uma etapa de
cada vez. A imputação de ausentes não é fator: ela é condição para o resto rodar, não
escolha de modelagem, e vem fixa do módulo de cada modelo.

**Por que fatorial e não uma etapa por vez.** Porque a Entrega 2 já provou que as etapas
conversam. O PCA sobre matriz não padronizada custa cerca de 0,065 de AUC; sobre matriz
padronizada, cerca de 0,002. Uma medição de uma etapa por vez devolve a média dos dois
contextos — algo como 0,033 — e esse número não descreve nenhuma situação real. O desenho
fatorial custa 16 células em vez de 12 e devolve efeito principal **e** interação do mesmo
cubo. A seleção entra como PCA de propósito, porque é ali que a interação foi medida, e a
pergunta aberta é se ela reaparece nos outros sete modelos ou se era um fato sobre o kNN.

**O que é reajustado dentro da célula.** Cinco dos oito modelos reajustam um hiperparâmetro
em cada célula, numa grade reduzida ao parâmetro que conversa com os fatores: o número de
vizinhos no kNN, o termo de regularização na MLP e na logística, o tamanho mínimo de folha
na árvore e a suavização de variância no naive bayes. A razão é que o melhor valor depende
do fator: o melhor k sem padronização não é o melhor k com padronização, porque numa escala
crua a distância vira a coluna de maior amplitude e vizinhança grande só soma ruído;
congelar o k faria a falta de escala parecer pior do que é, e o número do relatório sairia
inflado. Os três restantes — bagging, boosting e floresta — entram com hiperparâmetro
congelado, por custo, e **isso muda a redação**: para eles o efeito medido é um limite
superior, e a frase correta é que a técnica vale *até* X, não que vale X.

O reajuste só cumpre o que promete se o ótimo estiver dentro da grade, e num caso não
estava. A suavização do naive bayes multiplica a maior variância entre as colunas, então ela
não é livre de escala: a faixa da busca oficial cobre o ótimo enquanto não se padroniza, e
fica curta quando se padroniza, porque aí toda variância vale 1. Nos dez folds a busca
saturava no topo e o efeito de escala saía −0,1034 onde a dedução prevê zero. A ablação
passou a reajustar o naive bayes numa faixa própria, mais larga que a da busca oficial, sem
tocar na busca oficial nem nos números das §4.1 e §4.2; o contraste entre as duas faixas
está em `reports/final/analise/ablacao_nb_contraste_de_grade.csv`.

## Resultados

### Efeito principal de cada fator, por modelo

Cada efeito principal é a média das oito células com o fator ligado menos a média das oito
com ele desligado. Os dois lados têm oito células cada, por construção, e há teste que
confere esse equilíbrio — desequilíbrio aqui estragaria todos os efeitos de uma vez, sem
quebrar nada.

| modelo | escala | encoding | balanceamento | seleção | reajusta |
|---|---|---|---|---|---|
| logistica | **0,1513** | 0,0013 | −0,0060 | −0,1034 | sim |
| naive_bayes | **0,1229** | 0,0038 | 0,0011 | −0,1156 | sim |
| knn | **0,1087** | 0,0052 | 0,0000 | −0,0584 | sim |
| mlp | **0,1010** | 0,0083 | 0,0000 | −0,0973 | sim |
| bagging | 0,0686 | 0,0073 | −0,0114 | **−0,0827** | não |
| boosting | 0,0625 | 0,0053 | −0,0121 | **−0,0774** | não |
| arvore | 0,0623 | 0,0017 | −0,0174 | **−0,0842** | sim |
| floresta | 0,0505 | 0,0109 | −0,0086 | **−0,0618** | não |

Em negrito, o fator de maior efeito absoluto em cada modelo. A ordem dos quatro fatores é a
mesma nos oito — escala em primeiro, PCA em último — mas o fator dominante se divide em dois
grupos. Nos quatro modelos que não são conjunto de árvores o maior efeito é a padronização,
positivo, de 0,101 a 0,151. Nos quatro baseados em árvore o maior efeito é o PCA, negativo,
de −0,062 a −0,084: para eles o pré-processamento decide mais pelo que estraga do que pelo
que acrescenta. O encoding pelo alvo é o fator menor em todos, de 0,001 a 0,011, e o
balanceamento por descarte de maioria é nulo ou levemente negativo em todos.

**Para quem a escala é irrelevante, e por que a tabela acima não mostra isso.** Lida de
frente, a tabela diz que a padronização ajuda os oito. Isso é um artefato de o efeito
principal mediar as oito células com PCA junto com as oito sem, e metade do cubo tem PCA,
onde padronizar muda o resultado de qualquer modelo. Separando as duas metades, o efeito da
escala com o PCA desligado é:

| modelo | escala, PCA desligado | escala, PCA ligado |
|---|---|---|
| arvore | 0,0000 | 0,1245 |
| boosting | 0,0000 | 0,1249 |
| floresta | 0,0000 | 0,1010 |
| bagging | −0,0000 | 0,1372 |
| naive_bayes | −0,0055 | 0,2513 |
| mlp | 0,0020 | 0,2001 |
| logistica | 0,0484 | 0,2542 |
| knn | 0,0530 | 0,1644 |

**Os quatro modelos baseados em árvore dão exatamente zero**, até a quarta casa. Não é
coincidência nem sorte de arredondamento: a árvore escolhe limiar numa coluna de cada vez, a
padronização é transformação monótona, e transformação monótona não reordena os pontos de
corte candidatos. O algoritmo não pode enxergar a diferença, e a medição concorda. O naive
bayes dá −0,0055 pela mesma espécie de razão, estimando média e variância por coluna. Esses
cinco zeros são conferência do cubo inteiro: se a aritmética da ablação estivesse errada,
seria improvável que errasse justo nos casos em que a teoria diz qual número tem de sair.

Sobram **dois modelos para os quais a padronização vale por si**, e são os dois que a teoria
aponta: o kNN com 0,053, porque mede distância e sem escala a distância vira a coluna de
maior amplitude, e a logística com 0,048, porque o termo de regularização penaliza
coeficientes de colunas em unidades diferentes como se fossem comparáveis. A MLP, com
0,0020, fica junto dos invariantes, e esse é o resultado que mais surpreende o que se
esperaria de uma rede; ele depende de o termo de regularização ser reajustado dentro da
célula, e é também o número mais exposto à ressalva de saturação da grade descrita adiante.

Então a resposta a "qual técnica teve maior impacto" tem duas partes. Em média sobre o cubo,
a padronização. Mas o que de fato move os oito modelos é **não aplicar PCA sobre matriz não
padronizada**, e isso não é um fator, é um par.

### Sensibilidade: quanto cada modelo depende do pré-processamento

A amplitude entre a melhor e a pior das 16 células, por modelo. É a tradução direta da
pergunta "para quem o pré-processamento decide".

| modelo | amplitude | pior célula | melhor célula | reajusta |
|---|---|---|---|---|
| naive_bayes | 0,2597 | −0,2498 | escala+encoding+seleção | sim |
| logistica | 0,2596 | −0,2227 | escala+encoding | sim |
| mlp | 0,2114 | −0,2016 | escala+encoding | sim |
| arvore | 0,1868 | −0,1767 | encoding | sim |
| bagging | 0,1778 | −0,1719 | encoding | não |
| knn | 0,1737 | −0,1181 | escala+encoding | sim |
| boosting | 0,1631 | −0,1588 | encoding | não |
| floresta | 0,1351 | −0,1219 | escala+encoding | não |

**Os oito superam os 0,122 da Entrega 2**, de 0,135 na floresta a 0,260 no naive bayes. A
pergunta que abriu esta parte era se aquele número dizia algo sobre o pré-processamento ou
só sobre o kNN; diz sobre o pré-processamento, e era conservador. O kNN, que foi o modelo da
E2, é o sexto em sensibilidade aqui, não o primeiro.

A leitura que a §4.4 usa é a distância entre a amplitude e o ganho máximo. Em todos os oito a
pior célula está muito mais longe da referência do que a melhor: o melhor arranjo rende entre
0,004 e 0,056, enquanto o pior custa entre 0,118 e 0,250. **O pré-processamento aqui é muito
mais capaz de estragar do que de melhorar**, e a melhor célula dos oito modelos contém
encoding pelo alvo, com ou sem padronização junto.
![Quanto cada modelo se move quando o pré-processamento muda: a barra cinza é o pior arranjo e a azul o melhor, ambos contra a célula de referência](../../../reports/figuras/final/fig-al-sensibilidade.png)

A figura é a tabela acima desenhada em torno do zero, e o que ela mostra de imediato é a
assimetria: as barras cinzas, do pior arranjo, são de duas a quase quarenta vezes mais
longas que as azuis, do melhor. O kNN e a logística são os dois únicos casos em que a barra azul tem
tamanho visível, e são os mesmos dois modelos que ganham com padronização por mérito
próprio.

### Interações

A interação que motivou o desenho **reaparece nos oito modelos, sem exceção**:

| modelo | PCA sem escala | PCA com escala | interação |
|---|---|---|---|
| floresta | −0,1123 | −0,0113 | 0,1010 |
| knn | −0,1141 | −0,0027 | 0,1114 |
| arvore | −0,1465 | −0,0220 | 0,1245 |
| boosting | −0,1399 | −0,0150 | 0,1249 |
| bagging | −0,1514 | −0,0141 | 0,1372 |
| mlp | −0,1964 | 0,0017 | 0,1980 |
| logistica | −0,2063 | −0,0005 | 0,2059 |
| naive_bayes | −0,2440 | 0,0128 | 0,2568 |

O PCA custa entre 0,112 e 0,244 sobre matriz não padronizada e praticamente nada sobre
matriz padronizada — em dois modelos o sinal chega a inverter, com ganho pequeno. Na E2, com
o kNN fixo, os dois números eram 0,065 e 0,002; a direção é a mesma e a magnitude é maior sob
10 folds. Era a aposta do desenho e ela se pagou: uma medição de uma etapa por vez teria
reportado a média dos dois contextos em oito modelos de oito, e **a interação é maior que
qualquer efeito principal nos oito**.

A razão é geométrica e vale para qualquer modelo, o que explica a ausência de exceções: a
componente principal maximiza variância, e sem padronização a variância é dominada pela
coluna de maior amplitude bruta. As primeiras componentes passam a descrever essa coluna em
vez da estrutura dos dados, e o que chega ao modelo já perdeu o sinal — por isso até os
modelos invariantes a escala sofrem, já que o estrago acontece antes deles.

Duas outras famílias de interação passam o critério de força, ambas condicionadas à escala e
ambas pequenas perto da primeira. O **balanceamento por descarte de maioria conversa com a
escala em seis modelos**: ele custa até 0,032 sem padronização e quase nada com ela, porque
descartar maioria encolhe o treino e um treino menor pesa mais quando a geometria já está
ruim. O **encoding pelo alvo conversa com a escala em seis modelos**, trocando de sinal: sem
padronização rende de −0,006 a 0,001, com padronização rende de 0,004 a 0,022. Nenhuma das
duas muda a conclusão da seção, e as duas confirmam que a padronização é o fator que mais
condiciona os outros.

A interação é lida nos dois sentidos — o efeito do PCA condicionado à escala e o efeito da
escala condicionado ao PCA — e os dois valores têm de coincidir. Não é redundância: é
conferência da conta, e há teste que a exige.

## O que a Entrega 2 já tinha dito, e que sobrevive a 10 folds

Antes de medir qualquer coisa nova, refizemos a grade das 144 combinações em 10 folds, para
saber se as conclusões da E2 dependiam de uma partição em 5. Rodamos três vezes: a oficial
da E2, uma de controle com 5 folds nesta máquina — para separar o efeito do protocolo do
efeito do ambiente — e a final em 10 folds.

| rodada | desvio típico | combinações que empatam com o baseline |
|---|---|---|
| oficial, 5 folds, ambiente da E2 | 0,0142 | 105 |
| controle, 5 folds, esta máquina | 0,0143 | 105 |
| final, 10 folds | 0,0300 | 129 |

**Nenhuma das nove conclusões mudou de sinal.** Cinco se mantiveram palavra por palavra.
Três mudaram de "perde" para "empata" — marcar ausência, descartar maioria, selecionar por
informação mútua — e nos três casos o ganho médio é idêntico até a quarta casa: não foi a
conclusão que mudou, foi a régua que afrouxou com o desvio maior. O ambiente mexeu em
exatamente um caso, o encoding pelo alvo, que passa de "vence" a "empata" entre a rodada
oficial e a de controle, com ganho de +0,0074 contra +0,0075 — uma comparação pareada de 72
virou de lado.

A rodada de controle é o que torna essa leitura possível. Sem ela, comparar a oficial
diretamente com a de 10 folds teria reportado **quatro** conclusões alteradas, atribuindo ao
protocolo uma mudança que foi do ambiente. É um confundimento que custa pouco para evitar e
é caro de descobrir depois.

## Ligação com o resto do relatório

A §4.4 usa esta seção para explicar o ranking: se um modelo vence a §4.1 e é dos menos
sensíveis aqui, a vitória é do algoritmo; se vence e é dos mais sensíveis, parte do mérito é
do pipeline que o acompanha, e a frase do relatório tem de dizer isso. A Pessoa 3 recebe
desta seção a melhor célula de cada modelo, que é o pipeline com que a robustez é medida.
