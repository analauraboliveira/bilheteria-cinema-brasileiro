# 4.4 · Análise dos resultados

> Dona: Ana Raquel · Orçamento: parte das páginas da §4
>
> Esta seção **não repete tabela**. Ela explica mecanismo, e cita as tabelas das §4.1 e §4.3.

## O que esta seção responde

Por que o ranking da §4.1 tem a forma que tem. A exigência do enunciado é relacionar
propriedades do algoritmo às características do problema, e é isso que organiza a seção: não
"o modelo X venceu", mas "o modelo X venceu porque esta base tem tal propriedade e esse
algoritmo é o que a explora".

Se esta seção puder ser lida sem a §4.3, ela não está amarrada e precisa ser reescrita.

## As características da base que decidem

Quatro propriedades medidas nas entregas anteriores, e é contra elas que o desempenho de
cada algoritmo é interpretado.

**O alvo é um corte numa lei de potência.** O público segue distribuição de cauda muito
longa, e o rótulo vem de um limiar — o percentil 75 do ano anterior. A fronteira de decisão
não é uma região natural dos dados, é um corte imposto sobre uma variável contínua
assimétrica. Filmes logo abaixo e logo acima do limiar são quase idênticos nos atributos, e
nenhum algoritmo pode separá-los: existe um teto de acerto que não é culpa do modelo.

**A prevalência é de 25,3%, e o desbalanceamento não é onde se esperava.** É moderado, não
extremo. Foi o que fez as técnicas de balanceamento renderem tão pouco na Entrega 2 —
sintetizar minoria custou 0,0083 de AUC, descartar maioria custou 0,0014. Não há classe rara
a resgatar; há um corte difícil.

**As escalas são incomparáveis entre colunas.** Ano, contagens com cauda longa, indicadores
binários. É a propriedade que explica o maior efeito isolado da grade inteira.

**A dimensão é baixa.** Dezoito atributos de origem, 84 colunas no pior caso do encoding.
É a propriedade que explica por que reduzir dimensão não ajudou ninguém: a base não tem o
problema que o PCA e a seleção resolvem.

## Leitura do ranking

A ordem por AUC média está em `reports/final/modelos.csv` e é: floresta 0,883, boosting
0,883, bagging 0,881, logística 0,876, MLP 0,876, kNN 0,871, árvore 0,864, naive bayes
0,853. Entre o primeiro e o sexto há 0,012 de AUC, menos do que o desvio entre folds de
qualquer um deles. O Friedman rejeita que os oito sejam iguais, com p de 0,000007, mas o
que o Nemenyi separa é pouco: a diferença crítica é 3,3 postos e só sete dos vinte e oito
pares a superam, todos envolvendo a árvore ou o naive bayes. Os seis primeiros formam um
bloco que o pós-teste não divide, e a §4.1 já diz que por isso a entrega não anuncia
vencedor único.

A leitura segue três perguntas, nesta ordem.

**O vencedor venceu por algoritmo ou por pipeline?** Cruzamento da posição na §4.1 com a
amplitude da §4.3. Modelo bem colocado e pouco sensível ao pré-processamento venceu por
mérito próprio; modelo bem colocado e muito sensível venceu acompanhado, e a frase do
relatório tem de dizer de quanto foi a ajuda.

O cruzamento responde, e a resposta é limpa:

| posição | modelo | amplitude | posto de sensibilidade |
|---|---|---|---|
| 1 | floresta | 0,135 | 1º, o menos sensível |
| 2 | boosting | 0,163 | 2º |
| 3 | bagging | 0,178 | 4º |
| 4 | logistica | 0,260 | 7º |
| 5 | mlp | 0,211 | 6º |
| 6 | knn | 0,174 | 3º |
| 7 | arvore | 0,187 | 5º |
| 8 | naive_bayes | 0,260 | 8º, o mais sensível |

As duas ordens andam juntas: a correlação de postos entre posição e amplitude é 0,71, com p
de 0,047. **Quem está no topo é quem menos depende do pré-processamento.** A floresta vence
sendo o modelo que menos se move quando a grade muda, e o naive bayes fica em último sendo o
que mais se move. O vencedor venceu por algoritmo, não por pipeline, e essa é a frase que a
§4.1 não podia dizer sozinha.

Há uma ressalva que empurra na direção contrária e por isso vale citar: os três modelos de
menor amplitude — floresta, boosting e bagging — são exatamente os três que entram na
ablação com hiperparâmetro congelado. Congelar não encolhe a amplitude, aumenta: o modelo
que não se reajusta cai mais na célula hostil. A amplitude pequena deles foi medida apesar
do handicap, então o resultado é conservador, não inflado.

**Os métodos sensíveis à escala se separaram dos invariantes?** É a previsão que as
propriedades da base autorizam: kNN e MLP dependem da geometria do espaço e devem aparecer
no topo da tabela de sensibilidade; árvores e ensembles de árvore decidem por limiar numa
coluna de cada vez e devem aparecer embaixo. Se a medição desmentir, a explicação muda — e é
aí que a seção fica interessante, não onde ela confirma.

**Confirma no fator de que a previsão falava, e desmente no agregado.** São duas leituras
diferentes e é a diferença entre elas que interessa.

No efeito da escala com o PCA desligado, que é a condição em que a previsão faz sentido, a
separação é exata: árvore, boosting e floresta dão 0,0000, o bagging dá −0,0000 e o naive
bayes dá −0,0055, enquanto o kNN dá 0,0530 e a logística 0,0484. Os invariantes dão zero até
a quarta casa porque a padronização é transformação monótona e não reordena os cortes
candidatos de uma árvore. A previsão não só se confirma como acerta o valor.

Na amplitude total, não. A MLP aparece em 6º lugar de sensibilidade e o kNN em 3º, quando a
previsão os colocava no topo — e quem está no topo é o naive bayes, que é dos invariantes a
escala. O motivo é que a amplitude não mede escala: ela mede a distância entre a melhor e a
pior célula, e a pior célula é a mesma para os oito, PCA sobre matriz não padronizada. Esse
arranjo estraga qualquer modelo porque o estrago acontece antes do modelo, na projeção. A
amplitude mede, para todos, a profundidade do mesmo buraco.

A lição de redação é que "sensível ao pré-processamento" não é uma grandeza só. O kNN é
muito sensível à escala e pouco sensível ao resto; o naive bayes é indiferente à escala e
desabou no PCA. Um número único por modelo esconde os dois fatos.

**O que o empate está dizendo?** Vários modelos indistinguíveis entre si, sobre uma base de
2.590 filmes com dezoito atributos pré-estreia, é resultado substantivo e não falta de
resultado: sugere que o teto está nos atributos disponíveis, não na escolha do algoritmo.

## Custo computacional

Medido em `reports/final/custo_modelos.csv`, com `n_jobs=1` de propósito, cada modelo com o
pré-processamento que declara e o hiperparâmetro que a execução oficial escolheu. Tempos em
segundos, média de 10 folds de 2.331 filmes de treino e 259 de teste.

| modelo | ajuste | predição | por mil predições | no ajuste |
|---|---|---|---|---|
| bagging | 1,342 | 0,0574 | 0,222 | 96% |
| floresta | 1,158 | 0,0437 | 0,169 | 96% |
| boosting | 0,779 | 0,0178 | 0,069 | 98% |
| mlp | 0,730 | 0,0193 | 0,074 | 97% |
| logistica | 0,070 | 0,0194 | 0,075 | 78% |
| naive_bayes | 0,045 | 0,0192 | 0,074 | 70% |
| arvore | 0,038 | 0,0127 | 0,049 | 75% |
| knn | 0,032 | 0,0219 | 0,084 | 59% |

![Custo e acerto: quem está embaixo e à direita não se paga](../../../reports/figuras/final/fig-al-custo.png)

**O custo não decide nada nesta base, e é importante dizer isso antes dos detalhes.** Entre o
modelo mais caro e o mais barato há fator 27, mas em valor absoluto o mais caro treina em 1,4
segundo e a predição mais cara custa 0,084 segundo por mil filmes. Sobre 2.590 filmes nenhum
dos oito é inviável, e o argumento de custo só passaria a morder numa base ordens de grandeza
maior. O que a tabela sustenta é uma comparação relativa, não uma eliminação.

Dentro dessa comparação, o cruzamento com a §4.1 é desconfortável para os três primeiros
colocados. A floresta custa 13 vezes o que custa a logística e empata com ela pelo pós-teste.
O bagging é o mais caro dos oito e também empata. Se o critério fosse acerto por segundo
gasto, a escolha seria a logística, que ainda entrega coeficientes legíveis — e é essa a
conversa que a §4.1 remeteu para cá.

A previsão sobre os dois perfis opostos **se confirma na direção, e se corrige num detalhe.**
O kNN é o modelo com a menor fração no ajuste, 59%, e o que mais custa por mil predições,
0,084 segundo; a MLP é o oposto, 97% no ajuste. A correção é que o kNN não fica em 0% de
ajuste, como a frase "não ajusta nada" faria esperar: ajustar o kNN é ajustar o pipeline
inteiro, e o encoding e a padronização têm de ser estimados no treino como qualquer outro
passo. O que ele não faz é aprender parâmetro de modelo. Em 2.590 filmes esse pedaço fixo do
pipeline é maior que a construção do índice, e por isso a fração não desce mais.

Duas ressalvas de medição, para que a tabela não seja lida como mais firme do que é. O tempo
de parede numa máquina só, sem isolamento, só compara modelos na mesma rodada. E o primeiro
fold paga o aquecimento: no boosting ele custou 2,79 segundos contra cerca de 0,55 nos outros
nove, o que puxa a média de 0,563 de mediana para 0,779. A ordem dos modelos não muda, mas o
número do boosting é o menos estável da tabela.

O custo é reportado separado em ajuste e predição, porque os dois perfis desta seção são
opostos e a média esconderia isso. O kNN não ajusta nada — guarda a base — e paga tudo na
predição, onde precisa medir distância do caso novo a todos os exemplos de treino. A MLP faz
o inverso: treino iterativo caro, predição que é uma sequência de multiplicações de matriz.
Qual dos dois perfis importa depende do uso, e no uso deste trabalho — prever antes da
estreia, filme a filme, com a base inteira disponível — a predição é que acontece repetidas
vezes.

Dois números da Entrega 2 continuam valendo e entram na discussão: o custo do
pré-processamento é dominado pelo encoding por uma coluna por categoria, 2,21 segundos
contra 1,02 do encoding pelo alvo, e pela seleção por informação mútua, 2,60 contra 0,76 sem
reduzir. A normalização, que é a etapa que decide o resultado, separa a opção mais cara da
mais barata por 0,42 segundo. **A etapa que mais rende é quase de graça, e as duas mais
caras não rendem.**

## Limites desta análise

Quatro, e estão aqui porque são reais, não por formalidade.

**O k-fold aleatório é otimista.** A Entrega 2 mediu a diferença contra uma partição por
ano em doze combinações de pré-processamento: **0,137 de AUC em média**, de 0,049 na
combinação mais robusta a 0,239 no baseline, que caiu de 0,827 para 0,588. O valor de 0,087
citado em documentos anteriores é da Entrega 1 e mede outra coisa. Todo número desta §4 vive
dentro desse viés. O ranking é válido como comparação entre modelos sobre o mesmo protocolo;
não é estimativa do acerto que se obteria prevendo o próximo ano.

**Os folds não são blocos independentes.** Compartilham cerca de 90% do treino, e o Friedman
assume independência. O teste é otimista, e diferença significativa por margem estreita é
sugestiva, não conclusiva.

**Três dos oito modelos entram na ablação com hiperparâmetro congelado.** São o bagging, o
boosting e a floresta; os outros cinco reajustam um hiperparâmetro dentro de cada célula.
Para os três congelados o efeito medido de cada técnica é **limite superior**, e a frase
correta é que a técnica vale *até* X. O viés é para cima porque o modelo congelado não pode
se adaptar à célula hostil, cai mais do que cairia, e a distância entre as duas células sai
maior do que o fator sozinho explica.

**O pré-processamento da MLP é herdado de uma grade medida com o kNN.** É suposição
declarada. A ablação a testa, e a §4.3 reporta se ela se sustentou.

## O vencedor temporal não é o mesmo

A pergunta estava posta e a validação temporal da §4.2 respondeu: **o vencedor muda**.
Treinando em 1.522 filmes dos anos iniciais e testando nos 1.068 seguintes, em
`reports/final/robustez/temporal.csv`, a ordem fica boosting 0,824, MLP 0,816, bagging
0,815, floresta 0,815, kNN 0,815, logística 0,811, árvore 0,774, naive bayes 0,772. A
floresta, que tem a maior AUC nos 10 folds, cai para quarta; o boosting, que era segundo
por AUC média e primeiro por posto médio, assume.

É a conclusão que esta seção antecipava como a mais interessante, e ela precisa de duas
qualificações para não ser lida como mais do que é.

**A troca acontece dentro do bloco que o pós-teste já não separava.** A correlação de postos
entre as duas partições é 0,67, e os seis primeiros ficam em 0,0127 de AUC uns dos outros na
partição temporal, a mesma estreiteza que os separava por 0,012 nos 10 folds. Quem a §4.1
declarou indistinguível continua indistinguível, só que embaralhado numa ordem diferente. O
que o Nemenyi conseguiu separar não se mexeu: a árvore e o naive bayes são os dois últimos
nas duas partições, com folga de 0,037 para o sexto colocado.

**O otimismo é real e é menor do que o da Entrega 2.** Entre as duas partições cada modelo
perde de 0,056 a 0,087 de AUC, média de 0,068. A Entrega 2 mediu 0,137 em doze combinações
de pré-processamento, incluindo um baseline que desabou de 0,827 para 0,588. Os dois
números não se contradizem: aquele media a queda média de uma grade inteira, com arranjos
ruins dentro; este mede a queda dos oito modelos, cada um com o pipeline que a execução
oficial escolheu. Escolher bem o pré-processamento reduz o otimismo pela metade, e não o
elimina.

Uma discordância entre arquivos, para quem for conferir: a coluna de AUC em 10 folds de
`temporal.csv` é recalculada na §4.2 e difere de `modelos.csv` na quarta casa, o bastante
para trocar o bagging e o boosting entre si na ordem. Os valores de 10 folds citados nesta
seção são sempre os da §4.1; o otimismo é o da §4.2, calculado contra a coluna dela.

A consequência prática é a que a seção previa. Nenhum número desta §4 é estimativa do acerto
em produção, e a escolha de modelo para prever o próximo ano não se tira do ranking de 10
folds. Se a decisão tivesse de ser tomada hoje, o boosting e a logística são os candidatos:
o primeiro por liderar a partição que se parece com o uso real, a segunda por ficar a 0,013
dele custando 9 vezes menos e entregando coeficientes legíveis.
