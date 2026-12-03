# Previsão de sucesso de bilheteria de filmes brasileiros a partir de atributos conhecidos antes da estreia

Grupo 11 — CIN0144, Aprendizado de Máquina e Ciência de Dados

1st Ana Laura Barboza Oliveira dos Santos · 2nd Ana Raquel Rodrigues da Silva · 3rd Laura Virgínia do Nascimento Fonsêca

Centro de Informática — UFPE, Recife, Brasil

## Resumo

O Brasil lançou 2.626 longas-metragens em sala entre 1995 e 2024, boa parte deles com
fomento público, e a decisão de financiar um filme é tomada antes de qualquer sinal de
mercado. Este trabalho trata a pergunta como classificação binária: um filme é sucesso
quando o seu público supera o percentil 75 do público dos filmes brasileiros do ano
anterior, e o modelo só pode usar o que se sabe antes da estreia. A base reúne 2.590 filmes
com alvo definido, 18 atributos de origem e 25,3% de positivos, a partir de dados abertos da
ANCINE. Oito classificadores — kNN, árvore de decisão, regressão logística, Gaussian Naive
Bayes, perceptron de múltiplas camadas, floresta aleatória, bagging e boosting — são
comparados sobre a mesma partição de dez folds estratificados, com busca de hiperparâmetro
aninhada em cinco folds internos e seleção pela área sob a curva ROC. A maior AUC média é da
floresta, 0,883, e o melhor posto médio é do boosting; o teste de Friedman rejeita a
equivalência dos oito, mas o pós-teste de Nemenyi não separa os seis primeiros colocados, e
a distância entre o primeiro e o oitavo, 0,030 de AUC, é menor que o desvio entre folds do
oitavo. Uma ablação fatorial de quatro fatores por modelo mostra que a escolha de
pré-processamento move a AUC de 0,135 a 0,260, de quatro a nove vezes mais que a escolha de
algoritmo, e que o arranjo decisivo não é uma técnica isolada, mas a combinação de análise
de componentes principais sobre matriz não padronizada. Treinando até 2017 e testando de
2018 em diante, todos os modelos perdem de 0,056 a 0,087 de AUC e o boosting passa à frente.
A conclusão é de grupos e não de vencedor único: os três ensembles no topo, logística, MLP e
kNN indistinguíveis deles, árvore e Naive Bayes atrás.

**Palavras-chave:** aprendizado de máquina, classificação supervisionada, bilheteria,
cinema brasileiro, validação cruzada aninhada, pré-processamento, comparação de
classificadores.

## I. Introdução

A prospecção de público no cinema envolve decidir, com informação incompleta, quais projetos
merecem distribuição, fomento e sala. No Brasil essa decisão é em boa parte pública: o Fundo
Setorial do Audiovisual e as leis de incentivo sustentam uma fração relevante dos 2.626
longas-metragens lançados em sala entre 1995 e 2024. A pergunta deste trabalho é se dá para
saber, antes da estreia, quais desses filmes vão encontrar plateia.

O problema é formulado como classificação binária. Um filme é sucesso quando o seu público
supera o percentil 75 do público dos filmes brasileiros do ano anterior, e o vetor de
atributos contém apenas o que se sabe antes do lançamento: gênero, distribuidora, produtora,
direção, unidade da federação, fomento recebido e o histórico de público dessas entidades em
anos anteriores. A base vem de dados abertos da ANCINE [1], deflacionados pelo IPCA do Banco
Central, e tem 2.590 filmes com alvo definido, 18 atributos de origem e 25,3% de exemplos
positivos. Os desafios que ela apresenta são um alvo construído por corte sobre uma
distribuição de cauda muito longa, escalas incomparáveis entre colunas, categóricas de alta
cardinalidade, ausência estrutural nos históricos e atalhos temporais que inflam qualquer
resultado sem ensinar nada ao modelo.

Duas entregas anteriores delimitaram o terreno. A primeira mediu os atalhos que a base
oferece: a renda, que é o próprio público multiplicado pelo preço do ingresso, somava 0,161
de AUC; o número máximo de salas, atingido durante a carreira, somava 0,108; e o alvo pela
mediana global embutia o ano, com 85,6% de sucesso nos anos 1990 contra 26,3% nos anos 2020.
Os três saíram. A auditoria do alvo mostrou ainda que o público forma duas populações, a de
circuito limitado e a de lançamento comercial, com fronteira perto do percentil 69, e que a
mediana cai dentro da primeira; daí o corte no percentil 75, tomado do ano anterior para já
estar publicado no dia da estreia. A segunda entrega fixou o modelo, um kNN de sete
vizinhos, e mediu 144 formas de preparar os dados para ele: a normalização foi a etapa que
mais pesou, e a validação temporal mostrou que um empate em validação cruzada não garante
empate prevendo o futuro.

Agora o modelo varia. Comparamos oito classificadores sobre os mesmos 2.590 filmes, nos
mesmos dez folds estratificados, com o hiperparâmetro de cada um escolhido por validação
cruzada aninhada dentro de cada fold de treino. A comparação responde a três perguntas: qual
modelo ordena melhor os filmes por chance de sucesso, e quais não se distinguem dele; quanto
do resultado vem do modelo e quanto do pré-processamento, que a entrega anterior mediu só
com o kNN; e se a resposta se sustenta fora do protocolo principal, prevendo filmes de 2018
em diante com treino até 2017, trocando o corte do alvo para P50 e P90, e separando ficção
de documentário. O objetivo final é identificar uma abordagem que equilibre desempenho,
robustez, interpretabilidade e custo computacional.

A seção II apresenta os oito algoritmos e as técnicas de pré-processamento. A seção III
descreve a base, a mudança de alvo, o protocolo experimental e as métricas. A seção IV traz
os resultados: desempenho, visualizações, efeito do pré-processamento, robustez,
interpretabilidade, custo e a análise que amarra os três. A seção V conclui, com as
limitações e os trabalhos futuros.

## II. Conceitos básicos

### A. Algoritmos de classificação

A classificação supervisionada consiste em aprender uma função de decisão a partir de
exemplos rotulados. Os oito algoritmos avaliados aqui cobrem princípios de aprendizagem
diferentes — método baseado em instância, modelo linear, modelo probabilístico, rede neural,
árvore e três formas de combinar árvores —, e é essa diversidade que torna a comparação
informativa: cada um explora uma propriedade distinta da base descrita na seção III.

**1) k-vizinhos mais próximos (kNN).** O kNN não ajusta modelo. O ajuste guarda a base de
treino, e a decisão acontece na predição: dado um filme novo, o algoritmo mede a distância
dele a todos os filmes de treino, toma os k mais próximos e devolve a classe majoritária
entre eles. Não há parâmetro estimado nem função de perda minimizada, e a fronteira é o que
a vizinhança local produzir. A consequência prática é que o custo migra do treino para a
predição [2].

Três escolhas definem o algoritmo, e as três entraram na busca. O número de vizinhos é o
controle de viés e variância em forma explícita: com k igual a 1 a previsão é a do filme
mais parecido e basta um rótulo ruidoso para errar; com k grande a previsão converge para a
proporção da região inteira, e numa base com 25,3% de positivos o voto da maioria começa a
devolver fracasso em quase toda parte. A faixa testada vai de 1 a 51, só valores ímpares,
porque com duas classes um k par admite empate e o desempate da biblioteca é a ordem dos
rótulos, não uma decisão de modelagem. O peso do voto pode ser uniforme ou inverso à
distância; o segundo devolve parte da resolução que o k grande tira, porque o vizinho
distante que entrou só para completar a contagem deixa de valer tanto quanto o vizinho
colado. A métrica pode ser euclidiana ou Manhattan: a euclidiana soma quadrados e por isso é
dominada pela coluna em que a diferença é maior, enquanto a Manhattan distribui a influência
entre as colunas e costuma degradar mais devagar em dimensão alta [3], e a nossa matriz chega a
84 colunas com uma coluna por categoria.

A propriedade que mais importa para este trabalho é que a distância não tem unidade. O
algoritmo soma diferenças de colunas que medem coisas incomparáveis: o ano vai de 1996 a
2024, a contagem de filmes anteriores da distribuidora vai de 0 a 179, os indicadores de
fomento valem 0 ou 1. Sem correção de escala, a coluna de maior amplitude decide quem é
vizinho e as demais viram ruído.

**2) Regressão logística.** Apesar do nome, é um método de classificação: combina
linearmente os atributos e transforma a combinação em probabilidade pela função sigmoide [4], [5],
de modo que P(y = 1 | x) = 1 / (1 + exp(−(b0 + b·x))). A saída indica a chance de o filme
superar o limiar do ano anterior, e o modelo serve para medir quanto do fenômeno uma
fronteira linear já explica. O parâmetro C controla a força da regularização: quanto menor o
C, maior a penalização de coeficientes elevados. A penalização L1 pode zerar coeficientes,
enquanto a L2 tende a reduzi-los sem obrigá-los a zero. Também comparamos o ajuste com e sem
peso por classe, porque a classe positiva é 25,3% da base. Os coeficientes são úteis para a
interpretabilidade, desde que lidos junto com a escala de cada atributo, e mostram
associação do modelo, não relação causal.

**3) Gaussian Naive Bayes.** Aplica a regra de Bayes [4] assumindo independência condicional
entre os atributos dada a classe, o que leva a classificar pelo produto da probabilidade a
priori da classe pelas densidades condicionais de cada atributo, e modela cada atributo
numérico por uma normal dentro de cada classe. A hipótese é forte para dados de bilheteria,
e por isso o ajuste é comparado com e sem transformação por quantis, que aproxima as
distribuições marginais de uma normal. O parâmetro de suavização de variância adiciona um
termo de estabilização às variâncias e evita problema numérico em colunas de pouca
variação; sete valores entre 1e-12 e 1e-6 entram na busca.

**4) Perceptron de múltiplas camadas (MLP).** É o Perceptron [6] empilhado: cada unidade faz uma
soma ponderada das entradas mais um termo constante, seguida de uma função de ativação, e a
camada seguinte recebe como entrada a saída da anterior. O que torna o empilhamento útil é a
não-linearidade no meio; sem ela, uma camada linear sobre outra continua sendo uma
transformação linear e a rede colapsa num Perceptron só. Os pesos são ajustados por descida
de gradiente, com o erro propagado da saída para trás [7]. Ao contrário do kNN, a MLP tem função
de perda e parâmetros estimados, o que inverte o perfil de custo: treino caro e iterativo,
predição barata. Também introduz um modo de falha que o kNN não tem, o treino que não
converge dentro do orçamento de épocas.

Quatro hiperparâmetros entraram na busca. A arquitetura é o tamanho do espaço de hipóteses:
testamos oito, de uma camada de 16 unidades a duas camadas de 128 e 64, com teto deliberado,
porque com 2.331 filmes no treino de cada fold uma rede larga tem mais pesos do que
exemplos. O termo de regularização penaliza a soma dos quadrados dos pesos e cumpre, por
outro mecanismo, o mesmo papel que o k cumpre no kNN; a diferença é onde atuam, já que o k
muda quantos vizinhos votam e o termo de regularização muda quanto os pesos podem crescer. A
faixa varre sete ordens de grandeza, porque o valor adequado depende da escala dos
gradientes. A taxa de aprendizado inicial controla o tamanho do passo, com cinco valores de
0,0001 a 0,01. A parada antecipada reserva parte do treino para validação e interrompe
quando o erro nessa parte para de cair; entrou ligada e desligada, porque troca dados de
treino por um critério de parada e com 2.331 exemplos essa troca não é obviamente boa.

**5) Árvore de decisão.** A árvore [8] divide a base com uma pergunta por vez sobre um único
atributo e repete a divisão em cada metade até um critério de parada. Em cada nó ela escolhe,
entre todos os atributos e limiares possíveis, a pergunta que mais reduz a impureza dos dois
filhos, medida pelo índice de Gini ou pela entropia; as duas valem zero num nó puro e são
máximas com as classes meio a meio. A escolha é gulosa, cada corte é o melhor naquele nó sem
olhar adiante, e por isso a árvore encontrada não é necessariamente a melhor árvore
possível. A previsão de um filme novo é a proporção de sucessos na folha em que ele cai.

Daí vêm as duas propriedades que decidem como a árvore é preparada. Escala não importa: um
corte compara um atributo com um limiar, e qualquer transformação que preserve a ordem dos
valores preserva os cortes. E os cortes são paralelos aos eixos, de modo que a análise de
componentes principais, que gira os eixos, transforma um corte simples num atributo original
em combinação de vários componentes. A árvore tem viés baixo e variância alta: crescendo sem
freio chega a uma folha por filme e decora o treino, e trocar poucos filmes pode trocar o
primeiro corte e a árvore inteira. Os freios são a profundidade máxima e o número mínimo de
filmes por folha. O que ela oferece em troca é ser lida.

**6) Métodos ensemble.** Um ensemble combina muitos modelos instáveis num modelo melhor. Os
três usados aqui são feitos de árvores e atacam a fraqueza delas por dois caminhos.

No bagging [9], cada árvore é treinada numa reamostra com reposição do treino e a previsão é a
média das probabilidades. Árvores fundas têm viés baixo; a média mantém o viés e reduz a
variância, tanto mais quanto menos correlacionados forem os erros. Cerca de 37% dos filmes
ficam de fora de cada reamostra, o que já dá diversidade.

A floresta aleatória acrescenta uma segunda fonte de diversidade. Se um atributo é muito
melhor que os outros, todas as árvores do bagging começam por ele e erram juntas; a floresta [10], [11]
sorteia, a cada nó, um subconjunto dos atributos que podem ser usados no corte. Cada árvore
fica pior sozinha, mas as árvores ficam menos parecidas e a média melhora. A fração sorteada
é o hiperparâmetro central, e com 100% a floresta volta a ser o bagging — que tem módulo
próprio justamente para medir quanto do ganho vem do sorteio de atributos e quanto vem das
reamostras.

O boosting [12] constrói árvores em sequência: cada nova árvore é ajustada ao erro que a soma das
anteriores deixou, no gradient boosting ao gradiente da função de perda, e entra na soma
multiplicada pela taxa de aprendizado. Árvores rasas somadas assim aproximam fronteiras que
nenhuma delas desenha sozinha. O boosting ataca o viés, e por isso tende a decorar se somar
árvores demais; os freios são a taxa, o tamanho de cada árvore, a regularização L2 das
folhas e a parada antecipada, que separa 10% do treino e interrompe a soma quando a perda
nele para de cair. Usamos a versão com histogramas [13], que agrupa cada coluna em até 255 faixas
antes de procurar o corte, de modo que o custo de procurar o corte deixa de crescer com o
número de valores distintos da coluna.

Regressão linear não entra na comparação: o alvo é binário e não buscamos prever um valor
contínuo de público, de modo que ela não é o classificador apropriado neste protocolo.

### B. Técnicas de pré-processamento

O pipeline tem cinco etapas antes do modelo, nesta ordem: ausentes, encoding, normalização,
redução, balanceamento. A ordem não é convenção, é dependência. O encoding precisa de
colunas sem buraco. A normalização precisa de matriz numérica, que só existe depois do
encoding. A redução precisa de escala comparável, sob pena de a primeira componente
principal ser a coluna de maior variância bruta. O balanceamento vem por último porque
altera as linhas, não as colunas, e precisa agir sobre a matriz que o modelo vai de fato ver.

**1) Tratamento de ausentes.** A literatura [14] distingue três mecanismos de ausência:
completamente aleatória, aleatória dado o que se observa, e não aleatória, quando o motivo
da falta está ligado ao próprio valor. Nesta base há um quarto caso, que pesa mais que os
outros: a ausência estrutural. O histórico de sucesso da direção falta em 67,9% dos filmes
porque a direção nunca tinha lançado filme — o valor não existe, não foi perdido. Duas
estratégias foram testadas, ambas ajustadas só no treino de cada fold. A primeira imputa a
mediana do treino nas numéricas e a categoria mais frequente nas categóricas; mediana e não
média porque as contagens de fomento têm cauda longa, e o custo é tratar o estreante como
alguém de reputação mediana. A segunda faz a mesma imputação e acrescenta uma coluna 0/1 por
atributo com ausência, mais a categoria ausente nas categóricas, o que deixa o modelo ver
que o filme é de estreante. Para o kNN as duas empataram em 68 de 72 contextos; nas árvores
a indicadora tem papel mais direto, porque um único corte nela separa estreantes de
veteranos, e por isso os quatro modelos de árvore a usam.

**2) Normalização e padronização.** Atributos de escalas diferentes fazem com que algumas
colunas exerçam influência desproporcional sobre o treinamento, especialmente em algoritmos
baseados em distância e em métodos de otimização por gradiente. A padronização transforma
cada atributo subtraindo a média e dividindo pelo desvio-padrão, os dois estimados somente
no treino de cada fold. Não é previsão teórica que isso importe: a entrega anterior mediu, e
a padronização rendeu 0,0405 de AUC sobre não normalizar, o maior efeito isolado de qualquer
etapa do pipeline com o kNN fixo.

**3) Encoding de categóricas.** Duas alternativas. Uma coluna por categoria, com agrupamento
das raras, preserva a identidade de cada categoria ao custo de alargar a matriz. O encoding
pelo alvo substitui a categoria pela proporção de sucesso estimada nela, o que mantém a
matriz estreita e é a resposta usual para categóricas de alta cardinalidade [15]; a estimativa
passa por validação cruzada interna para não usar o próprio rótulo da linha que está sendo
codificada. Na entrega anterior o encoding pelo alvo rendeu 0,0074 de AUC.

**4) Seleção e redução de dimensionalidade.** A análise de componentes principais transforma
os atributos em componentes ortogonais ordenados por variância explicada, e a seleção por
informação mútua escolhe as colunas de maior dependência estatística com o alvo, incluindo
dependência não linear. As duas reduzem redundância e custo, mas componentes de baixa
variância podem conter informação discriminativa, e a projeção dificulta a leitura dos
atributos originais. Com 18 atributos de origem, nenhuma das duas ajudou na entrega
anterior: a componente principal custou 0,0178 de AUC e a seleção 0,0061.

**5) Balanceamento de classes.** Com 25,3% de sucessos, um classificador que responde sempre
fracasso acerta 74,7% sem ter aprendido nada. O desbalanceamento afeta pouco a ordem dos
filmes, que é o que a AUC mede, e muito a decisão com corte em 0,5, que é o que precisão,
revocação e F1 medem [17]. Há três formas de reagir, e todas agem só no treino. A subamostragem
remove fracassos sorteados até igualar as classes; é barata e descarta cerca de metade da
base. O SMOTE [16] cria sucessos sintéticos interpolando entre um sucesso e um de seus vizinhos
mais próximos; não descarta dado, mas em espaço com colunas indicadoras gera filmes que não
existem, e na entrega anterior teve uma vitória e seis derrotas pareadas em AUC. O peso por
classe não muda os dados, muda a conta: cada sucesso pesa cerca de três vezes mais na
impureza da árvore ou na perda do modelo, e é o balanceamento dos quatro modelos de árvore,
que o aceitam diretamente.

**6) Onde cada etapa é ajustada.** Todas as etapas vivem dentro de um objeto de pipeline
ajustado dentro de cada fold de treino, nunca sobre a base inteira. Fora disso, a média
usada para padronizar, as categorias vistas pelo encoding e as componentes da projeção
carregariam informação do fold de teste, e a AUC reportada seria a de um modelo que já viu a
prova. O balanceamento acrescenta uma exigência: o reamostrador só pode agir no ajuste,
nunca na predição, porque reamostrar o conjunto de teste mudaria a prevalência contra a qual
a métrica é calculada. Usamos o pipeline do `imbalanced-learn` [18] exatamente porque ele
respeita essa assimetria.

Uma ressalva vale para todos os números desta subseção: eles foram medidos com o kNN fixo e
descrevem o que o pré-processamento faz a um método baseado em distância. Não há razão para
esperar que uma árvore, que decide por limiar numa coluna de cada vez, reaja à padronização
do mesmo jeito. Responder qual técnica teve maior impacto com um número único sobre os oito
modelos seria a resposta errada para a pergunta certa, e é por isso que a seção IV-C mede
por modelo, com um desenho fatorial que separa o efeito de cada etapa do efeito da conversa
entre elas.

## III. Experimentos

### A. Base de dados

A listagem oficial da ANCINE de filmes brasileiros lançados em sala entre 1995 e 2024 é a
base primária, uma linha por filme. Ela é unida pelo número do CPB aos registros de fomento
direto, do Fundo Setorial do Audiovisual, e indireto, das leis de incentivo, da própria
ANCINE; o IPCA do Banco Central deflaciona a renda e a população do IBGE dá contexto de
mercado. São 2.626 filmes e 35 colunas, todas de fontes abertas, sem cadastro nem chave de
acesso, com o arquivo bruto versionado no repositório. A Tabela I descreve o vetor
preditivo.

**Tabela I — Composição do vetor preditivo.**

| grupo | variáveis | qtde. |
|---|---|---|
| temporal | ano de lançamento | 1 |
| histórico das entidades | filmes anteriores da direção, da distribuidora e da produtora; histórico de público de cada uma | 6 |
| fomento | indicadores de incentivo e de FSA, contagens de projetos, coprodução | 5 |
| nominais | gênero, UF, distribuidora, origem do fomento | 4 |
| ordinais | experiência da direção, porte da distribuidora | 2 |
| alvo | público acima do P75 do ano anterior (0 ou 1) | 1 |

São doze atributos numéricos, quatro nominais e dois ordinais. Os históricos são o logaritmo
da mediana do público dos filmes da mesma entidade em anos estritamente anteriores; um teste
no código multiplica por mil o público de um ano e confere que nenhum histórico daquele ano
ou de antes muda. Renda, salas e qualquer coluna conhecida só depois da estreia ficam fora,
e a montagem da matriz de atributos interrompe a execução se uma delas aparecer.

**1) Análise exploratória.** O público tem cauda muito longa: mediana de 2.806 espectadores
e média de 148.399, assimetria 10,0 e curtose 135,2. O 1% de maior público concentra 36% do
total e a metade de menor público fica com 0,28%. A cauda não é valor extremo a remover: ela
é o fenômeno que queremos prever. No logaritmo do público, uma mistura de duas gaussianas
separa os filmes de circuito limitado dos lançamentos comerciais na altura do percentil
68,7. O número de lançamentos cresceu catorze vezes entre 1995 e 2024 e o público mediano
por filme caiu quinze vezes, boa parte por documentários de circuito limitado.

Fora dos históricos, a maior ausência é de 0,46%, nas colunas de fomento. Nos históricos ela
é alta — 67,9% na direção, 59,6% na produtora e 20,8% na distribuidora — e estrutural: em
mais de 99,8% dos casos a entidade nunca tinha lançado filme antes. Não é dado perdido, é
estreia, e o tratamento precisa deixar o modelo ver isso.

Há redundância declarada entre atributos, e ela é deliberada. A contagem de filmes
anteriores da direção e a experiência da direção dizem quase a mesma coisa, assim como os
indicadores de fomento e a origem do fomento; a análise de importância da subseção IV-E
mostra o efeito disso, já que atributos correlacionados dividem a importância entre si e os
atributos de fomento quase somem diante da distribuidora. Os pares redundantes ficaram na
base porque as técnicas de seleção e de redução entram na comparação justamente para medir
se removê-los ajuda.

A cardinalidade das categóricas é o outro problema da base. Distribuidora tem 455
categorias, 278 delas com um único filme, e direção tem 1.738. Por isso as identidades
entram pelos históricos e pelas contagens, e não como categorias; as nominais restantes
passam por uma coluna por categoria, com agrupamento das raras, ou por encoding pelo alvo,
conforme o modelo.

**2) Mudança de alvo.** O enunciado sugere definir sucesso como público acima da mediana.
Com a mediana global, 85,6% dos filmes dos anos 1990 são sucesso e só 26,3% dos anos 2020: o
modelo aprende o calendário. A mediana do próprio ano resolve isso, mas só se conhece depois
de todas as estreias do ano, e separa filmes pequenos de filmes pequenos. O alvo adotado é o
percentil 75 do público dos filmes brasileiros do ano anterior, perto da fronteira entre as
duas populações e já publicado no dia da estreia. Ficam 2.590 filmes com alvo — saem 22 sem
público informado e 14 de 1995, que não têm ano anterior — e 25,3% deles são sucesso. A
proporção fica entre 23,0% e 29,1% nas quatro décadas, porque o limiar acompanha o ano;
dentro da década de 2020 ela oscila de 10,2% em 2020 a 34,9% em 2021, efeito de um limiar
que vem de um ano de mercado muito diferente.

### B. Protocolo experimental

**1) Divisão dos dados e prevenção de vazamento.** Para comparar os oito classificadores de
forma consistente, adotamos validação cruzada estratificada com dez folds externos [19],
embaralhamento e semente 42. Cada filme entra uma única vez no teste externo, e os mesmos
pares de treino e teste são reutilizados por todos os modelos, o que torna as comparações
pareadas. Essa é a partição oficial, gravada em `reports/final/folds.csv`.

Em cada treino externo, uma segunda validação cruzada estratificada com cinco folds internos
seleciona os hiperparâmetros maximizando a área sob a curva ROC. O fold externo não
participa da busca, da escolha do modelo nem da configuração do pré-processamento [20]. Cada
classificador é encapsulado no pipeline do `imbalanced-learn`, com as etapas na ordem da
seção II-B, de modo que nenhum transformador é ajustado com exemplos do teste; o
balanceamento, quando escolhido, só acontece durante o ajuste. O encoding pelo alvo também
realiza validação cruzada interna, para não usar diretamente o próprio rótulo na codificação
de uma amostra de treino.

A divisão aleatória estratificada é a partição principal. O experimento temporal, com treino
até 2017, é análise de robustez separada e está na seção IV-D, não é um fold da validação
principal.

**2) Modelos e espaço de busca.** Os oito classificadores são os do `scikit-learn`, com o
boosting na versão por histogramas, e o pipeline que os envolve é o do `imbalanced-learn`. A
Tabela II registra o espaço de busca de cada modelo e a estratégia usada. As faixas de vizinhança, profundidade e tamanho de folha permitem comparar
fronteiras locais e diferentes níveis de complexidade; os parâmetros de regularização e
suavização investigam o controle da variância e a estabilidade numérica; os tamanhos de
redes e ensembles foram limitados para adequar a capacidade aos 2.331 filmes de treino de
cada fold.

**Tabela II — Espaço de busca dos oito classificadores.**

| modelo | parâmetros e valores | estratégia |
|---|---|---|
| regressão logística | C em 0,001 a 100 por década; penalização L1 ou L2; com e sem peso por classe | grade, 24 pontos |
| Gaussian Naive Bayes | suavização de variância, 7 valores de 1e-12 a 1e-6; transformação por quantis ligada ou desligada | grade, 14 pontos |
| kNN | k ímpar de 1 a 51; peso uniforme ou por distância; euclidiana ou Manhattan; com e sem reamostragem | grade, 208 pontos |
| MLP | 8 arquiteturas, de (16) a (128, 64); regularização em 7 ordens de grandeza; taxa inicial de 0,0001 a 0,01; parada antecipada ligada ou desligada; com e sem reamostragem | aleatória, 25 de 1.120 pontos |
| árvore | Gini ou entropia; profundidade de 2 a 12 e sem limite; folha de 1 a 100 filmes; com e sem peso por classe | grade, 216 pontos |
| bagging | número de árvores; frações de amostras e de colunas; profundidade; peso por classe na árvore base | grade, 54 pontos |
| floresta | fração de atributos por nó: raiz, 33%, 50%, 75%; tamanho de folha; peso por classe | grade, 48 pontos |
| boosting | taxa de aprendizado; número máximo de folhas; regularização L2; tamanho de folha; peso por classe | aleatória, 30 de 288 pontos |

A busca da MLP e a do boosting são aleatórias [21] por custo, e a justificativa não é só essa:
quando poucos eixos dominam o resultado, a busca aleatória cobre melhor a faixa de cada eixo
que uma grade do mesmo tamanho, porque a grade repete valores dos eixos irrelevantes.

A seleção é específica de cada fold: não se define um único conjunto de hiperparâmetros
vencedores para a validação inteira. Os valores escolhidos em cada fold são gravados em
`reports/final/hiperparametros.csv`. A Tabela III registra, para cada modelo, a configuração
mais frequente nas dez buscas internas, com desempate pela AUC interna, exclusivamente como
ponte para as análises posteriores; nenhum parâmetro foi escolhido pela avaliação externa.

**Tabela III — Configuração representativa de cada modelo, pela moda das dez buscas
internas.**

| modelo | configuração |
|---|---|
| logística | C = 0,1; L2; com peso por classe |
| Naive Bayes | suavização 1e-12; quantis desativados |
| kNN | k = 41; euclidiana; pesos uniformes; sem reamostragem |
| MLP | uma camada de 16 unidades; regularização 10; taxa 0,001; sem parada antecipada; sem reamostragem |
| árvore | profundidade 10; folha de 50 filmes; Gini; sem peso por classe |
| bagging | peso por classe na árvore base; folha de 5; 50% das colunas; 50% das amostras |
| floresta | peso por classe; raiz do número de colunas por nó; folha de 10 |
| boosting | peso por classe; L2 igual a 10; taxa 0,2; até 7 folhas; folha de 10 |

**3) Ambiente computacional e reprodutibilidade.** As partições usam semente 42 e os módulos
fixam semente nos algoritmos com aleatoriedade. A execução oficial rodou duas vezes em
Linux x86-64, com Python 3.12.16, scikit-learn 1.9.1 [22], NumPy 2.5.5, pandas 3.1.2 e
imbalanced-learn 0.14.2, e as versões ficam gravadas em `reports/final/ambiente.json`. A
consolidação verificou 80 avaliações externas por rodada, dez por modelo, matrizes somando
2.590 filmes por modelo e igualdade numérica dos resultados por fold, curvas ROC, matrizes,
coeficientes e hiperparâmetros entre as duas rodadas, excluindo tempos. Os resultados por
fold, as curvas, as matrizes e as configurações vencedoras ficam em `reports/final/` e
permitem reconstruir as tabelas e as figuras sem repetir as buscas.

Uma diferença de ambiente ficou registrada. O kNN de sete vizinhos da entrega anterior
registrava AUC 0,8373897574 e no ambiente atual registra 0,8374368605; o ambiente anterior
era Windows, com Python 3.12.10, scikit-learn 1.9.0, pandas 3.0.5 e NumPy 2.5.2. A diferença
de ambiente é hipótese, não causa confirmada, e o teste original foi preservado. A falha não
ocorreu nas duas rodadas oficiais do kNN ajustado.

### C. Métricas de avaliação

Tomando o filme de sucesso como classe positiva e denotando por VP, VN, FP e FN os
verdadeiros positivos, verdadeiros negativos, falsos positivos e falsos negativos, a
precisão é VP/(VP+FP), a revocação é VP/(VP+FN), a acurácia é (VP+VN)/(VP+VN+FP+FN) e o F1 é
a média harmônica entre precisão e revocação. A área sob a curva ROC [23] mede a capacidade de
ordenar os filmes a partir dos escores, sem fixar limiar, e é a métrica de seleção em toda a
busca. A precisão média acompanha porque, com 25,3% de positivos, ela é mais sensível ao que
acontece na classe minoritária.

A acurácia é reportada por exigência do enunciado e não é critério de decisão: um
classificador que responda sempre fracasso já alcança 74,7% na base. A matriz de confusão
média é a média elemento a elemento das matrizes dos dez folds de teste, cerca de 259 filmes
cada, com corte em 0,5. Para cada fold externo registramos acurácia, F1, precisão,
revocação, AUC e precisão média, além dos tempos de busca, reajuste e predição; cada modelo
recebe média e desvio-padrão amostral calculados sobre os seus dez folds externos. Um modelo
que não complete os dez folds não entra no resumo de desempenho.

## IV. Resultados e discussões

Os resultados seguem a ordem em que as perguntas da introdução foram postas: primeiro qual
modelo prevê melhor e quais não se distinguem dele, depois o que as visualizações mostram
que a tabela de médias esconde, depois quanto do resultado vem do pré-processamento, depois
se a resposta sobrevive fora do protocolo principal, e por fim em que os modelos se apoiam e
quanto custam. A última subseção amarra os cinco. Salvo indicação contrária, as médias
atribuem o mesmo peso a cada fold.

### A. Desempenho dos modelos

A Tabela IV traz os oito modelos por seis métricas, cada célula como média mais ou menos
desvio-padrão amostral sobre os dez folds externos, em ordem decrescente de AUC.

**Tabela IV — Desempenho externo nos dez folds (média ± desvio-padrão amostral).**

| # | modelo | AUC | precisão média | F1 | revocação | precisão | acurácia |
|---|---|---|---|---|---|---|---|
| 1 | floresta | 0,8833 ± 0,0201 | 0,7517 ± 0,0397 | 0,6901 ± 0,0347 | 0,7063 ± 0,0937 | 0,6900 ± 0,0761 | 0,8409 ± 0,0189 |
| 2 | boosting | 0,8827 ± 0,0211 | 0,7543 ± 0,0350 | 0,6926 ± 0,0333 | 0,7094 ± 0,0883 | 0,6914 ± 0,0823 | 0,8413 ± 0,0225 |
| 3 | bagging | 0,8812 ± 0,0226 | 0,7537 ± 0,0418 | 0,7009 ± 0,0374 | 0,6925 ± 0,0602 | 0,7155 ± 0,0638 | 0,8510 ± 0,0194 |
| 4 | logística | 0,8763 ± 0,0203 | 0,7380 ± 0,0467 | 0,6850 ± 0,0244 | 0,7019 ± 0,0848 | 0,6837 ± 0,0791 | 0,8371 ± 0,0218 |
| 5 | MLP | 0,8760 ± 0,0204 | 0,7390 ± 0,0386 | 0,6786 ± 0,0419 | 0,6603 ± 0,0835 | 0,7130 ± 0,0875 | 0,8421 ± 0,0273 |
| 6 | kNN | 0,8714 ± 0,0298 | 0,7151 ± 0,0540 | 0,6523 ± 0,0473 | 0,6239 ± 0,0977 | 0,7089 ± 0,1083 | 0,8320 ± 0,0326 |
| 7 | árvore | 0,8637 ± 0,0228 | 0,6989 ± 0,0403 | 0,6640 ± 0,0359 | 0,6590 ± 0,0854 | 0,6827 ± 0,0773 | 0,8324 ± 0,0199 |
| 8 | Naive Bayes | 0,8534 ± 0,0306 | 0,6796 ± 0,0761 | 0,6697 ± 0,0416 | 0,7264 ± 0,0474 | 0,6224 ± 0,0453 | 0,8189 ± 0,0249 |

A coluna que importa ler primeiro não é a da média, é a do desvio. Ela diz quanto o resultado
muda só por mudar a partição, e é a régua contra a qual toda diferença é julgada. A leitura
que ela impõe é desconfortável para quem queria um pódio: a distância entre o primeiro e o
oitavo colocado, 0,0299 de AUC, é menor que o desvio-padrão do próprio oitavo colocado,
0,0306. Os oito modelos cabem dentro do ruído de um deles.

Duas leituras laterais da tabela reaparecem adiante. A acurácia mais alta é do bagging, que
é o terceiro em AUC, mais uma razão para não decidir por ela. E o Naive Bayes, último em AUC
e em precisão, é o primeiro em revocação, com 0,7264: ele não é um modelo ruim, é um modelo
que erra para o outro lado, chutando sucesso com mais frequência que os demais. Dizer apenas
que ficou em oitavo esconde isso.

A maior AUC média é a da floresta, 0,8833, mas o melhor posto médio sobre os dez folds é do
boosting, 2,7 contra 2,8 da floresta: a floresta ganha na média e o boosting ganha na
contagem de folds. Essa inversão já é parte do resultado, porque as duas réguas mais
naturais discordam sobre quem é o primeiro e a diferença entre eles, 0,0006 de AUC, é trinta
vezes menor que o desvio de qualquer um dos dois. A Fig. 1 mostra a dispersão por fold que a
tabela de médias esconde.

![Fig. 1. AUC de cada modelo em cada um dos dez folds externos. A dispersão por fold é maior que a distância entre modelos vizinhos.](../../reports/figuras/final/fig-al-modelos.png)

**1) Teste estatístico.** O enunciado não pede teste de hipótese. Fazemos o teste porque com
oito modelos comparados sobre os mesmos folds o risco de multiplicidade é real, e porque a
pergunta sobre significância tem resposta estabelecida para este desenho: teste de Friedman [24]
sobre os postos dos oito modelos em cada fold, seguido do pós-teste de Nemenyi [25].

O Friedman rejeita a hipótese de que os oito modelos são equivalentes, com estatística 36,03
a 7 graus de liberdade e p igual a 7,1 × 10⁻⁶. Há diferença em algum lugar entre os oito, e
o Nemenyi é quem diz onde. A diferença crítica para oito modelos em dez folds é de 3,320
postos, calculada no código e conferida contra a tabela publicada por Demšar [26]. Dos 28 pares
possíveis, o Nemenyi separa sete, e todos os sete envolvem a árvore ou o Naive Bayes
(Tabela V).

**Tabela V — Os sete pares separados pelo pós-teste de Nemenyi, de 28 possíveis. A diferença
crítica é 3,320 postos.**

| par | distância entre postos |
|---|---|
| boosting × Naive Bayes | 5,0 |
| floresta × Naive Bayes | 4,9 |
| bagging × Naive Bayes | 4,4 |
| logística × Naive Bayes | 3,6 |
| MLP × Naive Bayes | 3,6 |
| boosting × árvore | 3,6 |
| floresta × árvore | 3,5 |

Nenhum par entre os seis primeiros colocados é separado. Em grupos de modelos que o teste
não consegue distinguir entre si, o resultado são três faixas sobrepostas: a primeira com
boosting, floresta, bagging, logística, MLP e kNN; a segunda com bagging, logística, MLP,
kNN e árvore; a terceira com kNN, árvore e Naive Bayes. A sobreposição é o resultado, não um
defeito da apresentação: o kNN aparece nas três faixas, e o bagging, a logística e a MLP
aparecem em duas. O que o teste autoriza a afirmar é estreito — que os três ensembles e a
logística são melhores que o Naive Bayes, e que os dois melhores ensembles são melhores que
a árvore isolada. Nada além disso. A Fig. 2 desenha essas faixas.

![Fig. 2. Diagrama de diferença crítica. Modelos ligados pela mesma barra não são separados pelo pós-teste.](../../reports/figuras/final/fig-al-diferenca-critica.png)

Quatro dos sete pares separados têm distância entre 3,5 e 3,6, contra uma diferença crítica
de 3,320, margem de menos de 10%. A ressalva que acompanha o teste é o motivo de não
tratá-los como equivalentes aos dois pares de distância 4,9 e 5,0: o Friedman trata os folds
como blocos independentes, e os nossos não são [27], porque dois folds de uma validação cruzada
em dez partes compartilham cerca de 90% dos exemplos de treino. A consequência conhecida é
que a variância entre folds é subestimada e o teste é otimista. Mantemos o teste porque ele
é o padrão da área para este desenho, e registramos o limite porque ele é real. Na prática,
as separações por margem estreita devem ser lidas como sugestivas; as de distância 4,4 para
cima sobrevivem com folga a qualquer correção plausível desse otimismo.

Uma régua alternativa merece registro, porque é a que a entrega anterior usava e porque ela
falha aqui. Naquela entrega, dois modelos empatavam quando a diferença entre as médias era
menor que o maior dos dois desvios; aplicada a estes dados, essa regra declara que os oito
modelos empatam entre si, inclusive o Naive Bayes, cuja diferença para a floresta, 0,0299, é
menor que o desvio dele, 0,0306. Dá para mostrar que ela está errada aqui sem recorrer a
teoria: o Naive Bayes perde da floresta nos dez folds, sem exceção. O que a regra antiga
mede é o desvio de cada modelo isoladamente, e o que a comparação pede é o desvio da
diferença entre eles; como os dois veem os mesmos folds, um fold difícil é difícil para
ambos, e a diferença é muito mais estável que qualquer um dos dois níveis. Ignorar o
pareamento infla a régua até o ponto em que nada se separa de nada.

### B. Visualizações

**1) Curvas ROC.** A curva ROC mostra, para cada corte possível da probabilidade prevista, a
fração de sucessos encontrados contra a fração de fracassos chamados de sucesso. A curva de
cada modelo na Fig. 3 é a média vertical das dez curvas de fold, interpolada numa grade
comum, com faixa de um desvio entre folds; a AUC da legenda é a mesma da Tabela IV. As
curvas de cada fold, uma figura por modelo, estão em
`reports/figuras/final/fig-lf-roc-folds.png`.

![Fig. 3. Curvas ROC médias dos oito modelos, com faixa de um desvio-padrão entre folds.](../../reports/figuras/final/fig-lf-roc.png)

O que ler na figura é onde as curvas se separam. Duas curvas com a mesma AUC podem se
cruzar: uma acerta mais no começo, entre os filmes de maior probabilidade, e a outra no
meio. Para quem decide fomento, o começo da curva é o que importa, porque é ali que estão os
filmes que o modelo apontaria com mais confiança.

As curvas se separam no começo e se juntam depois. Com 5% de falsos positivos, os três
ensembles encontram 54% dos sucessos, a logística e o kNN 52%, a árvore 49% e o Naive Bayes
44%; com 10%, os ensembles chegam a 71%, a logística a 69% e o Naive Bayes a 62%. Com 20% de
falsos positivos a logística, com 81,2%, já alcança os ensembles, e de 30% em diante as oito
curvas ficam a menos de cinco pontos uma da outra. A floresta, de maior AUC média, não domina
a curva inteira: o boosting fica igual ou um pouco acima dela em todos esses pontos. A
vantagem dos ensembles está no trecho que interessa a quem decide fomento, e o Naive Bayes é
o mais fraco justamente ali.

**2) Matrizes de confusão médias.** A Tabela VI e a Fig. 4 trazem a média das contagens dos
dez folds de teste, com corte em 0,5.

![Fig. 4. Matrizes de confusão médias dos oito modelos, em contagens por fold.](../../reports/figuras/final/fig-lf-matrizes.png)

**Tabela VI — Matriz de confusão média em contagens por fold, e as taxas que dela decorrem.**

| modelo | VN | FP | FN | VP | especificidade | revocação | precisão |
|---|---|---|---|---|---|---|---|
| Naive Bayes | 164,6 | 29,0 | 17,9 | 47,5 | 0,850 | 0,726 | 0,621 |
| boosting | 171,5 | 22,1 | 19,0 | 46,4 | 0,886 | 0,709 | 0,677 |
| floresta | 171,6 | 22,0 | 19,2 | 46,2 | 0,886 | 0,706 | 0,677 |
| logística | 170,9 | 22,7 | 19,5 | 45,9 | 0,883 | 0,702 | 0,669 |
| bagging | 175,1 | 18,5 | 20,1 | 45,3 | 0,904 | 0,693 | 0,710 |
| MLP | 174,9 | 18,7 | 22,2 | 43,2 | 0,903 | 0,661 | 0,698 |
| árvore | 172,5 | 21,1 | 22,3 | 43,1 | 0,891 | 0,659 | 0,671 |
| kNN | 174,7 | 18,9 | 24,6 | 40,8 | 0,902 | 0,624 | 0,683 |

O Naive Bayes tem a maior revocação, 72,6%, e paga por ela com 29 falsos positivos por fold,
de seis a dez a mais que os outros; é o modelo de menor precisão. Boosting, floresta e
logística encontram cerca de 70% dos sucessos com 22 falsos positivos. O bagging troca um
ponto e meio de revocação por quatro falsos positivos a menos e tem a maior precisão, 71,0%.
O kNN e a MLP são os mais conservadores no corte de 0,5: poucos falsos positivos, mas deixam
passar de 22 a 25 sucessos por fold. Como a ordem pela AUC não depende do corte e a matriz
depende, essas diferenças dizem mais sobre a calibração de cada modelo do que sobre a
capacidade de ordenar os filmes.

### C. Efeito do pré-processamento

A pergunta aqui é qual técnica de pré-processamento teve maior impacto no desempenho. A
resposta curta é que depende do modelo, e esta subseção existe para mostrar de quanto
depende.

**1) Por que a resposta não pode ser um número só.** A entrega anterior mediu o
pré-processamento com o modelo fixo: 144 combinações, kNN com sete vizinhos. O resultado foi
que o pré-processamento move a AUC em 0,122 entre a melhor e a pior combinação, com o mesmo
modelo nos dois extremos. O número é grande e é verdadeiro para um método baseado em
distância, mas nada nele autoriza estendê-lo aos outros sete modelos. Uma árvore de decisão
escolhe limiar numa coluna de cada vez e é invariante a transformação monótona de escala;
esperar que a padronização lhe renda os mesmos 0,0405 que rendeu ao kNN seria ignorar como o
algoritmo funciona.

**2) O desenho fatorial.** Quatro fatores binários, cada um ligado ou desligado: escala, sem
normalização contra padronização; encoding, uma coluna por categoria contra média do alvo na
categoria; seleção, sem redução contra componentes principais; balanceamento, sem correção
contra descarte de maioria. As quatro opções desligadas formam a célula de referência, que é
exatamente o baseline da entrega anterior. São 16 células por modelo, e todas as 16 são
medidas. A imputação de ausentes não é fator: ela é condição para o resto rodar, não escolha
de modelagem, e vem fixa do módulo de cada modelo.

O desenho é fatorial, e não uma etapa por vez, porque a entrega anterior já tinha mostrado
que as etapas conversam. A projeção em componentes principais sobre matriz não padronizada
custava cerca de 0,065 de AUC; sobre matriz padronizada, cerca de 0,002. Uma medição de uma
etapa por vez devolve a média dos dois contextos, algo como 0,033, e esse número não descreve
nenhuma situação real. O desenho fatorial custa 16 células em vez de 12 e devolve efeito
principal e interação do mesmo cubo.

Cinco dos oito modelos reajustam um hiperparâmetro em cada célula, numa grade reduzida ao
parâmetro que conversa com os fatores: o número de vizinhos no kNN, o termo de regularização
na MLP e na logística, o tamanho mínimo de folha na árvore e a suavização de variância no
Naive Bayes. A razão é que o melhor valor depende do fator — o melhor k sem padronização não
é o melhor k com padronização, porque numa escala crua a distância vira a coluna de maior
amplitude e vizinhança grande só soma ruído. Congelar o k faria a falta de escala parecer
pior do que é. Bagging, boosting e floresta entram com hiperparâmetro congelado, por custo, e
isso muda a redação: para eles o efeito medido é limite superior, e a frase correta é que a
técnica vale até X, não que vale X.

O reajuste só cumpre o que promete se o ótimo estiver dentro da grade, e num caso não
estava. A suavização do Naive Bayes multiplica a maior variância entre as colunas, então ela
não é livre de escala: a faixa da busca oficial cobre o ótimo enquanto não se padroniza, e
fica curta quando se padroniza, porque aí toda variância vale 1. A ablação passou a
reajustar o Naive Bayes numa faixa própria, mais larga que a da busca oficial, sem tocar na
busca oficial nem nos números das subseções IV-A e IV-B.

**3) Efeito principal de cada fator.** Cada efeito principal é a média das oito células com
o fator ligado menos a média das oito com ele desligado (Tabela VII). Os dois lados têm oito
células cada por construção, e há teste que confere esse equilíbrio.

**Tabela VII — Efeito principal de cada fator sobre a AUC, por modelo. Em negrito, o fator
de maior efeito absoluto. A última coluna diz se o modelo reajusta hiperparâmetro dentro da
célula.**

| modelo | escala | encoding | balanceamento | seleção | reajusta |
|---|---|---|---|---|---|
| logística | **0,1513** | 0,0013 | −0,0060 | −0,1034 | sim |
| Naive Bayes | **0,1229** | 0,0038 | 0,0011 | −0,1156 | sim |
| kNN | **0,1087** | 0,0052 | 0,0000 | −0,0584 | sim |
| MLP | **0,1010** | 0,0083 | 0,0000 | −0,0973 | sim |
| bagging | 0,0686 | 0,0073 | −0,0114 | **−0,0827** | não |
| boosting | 0,0625 | 0,0053 | −0,0121 | **−0,0774** | não |
| árvore | 0,0623 | 0,0017 | −0,0174 | **−0,0842** | sim |
| floresta | 0,0505 | 0,0109 | −0,0086 | **−0,0618** | não |

A ordem dos quatro fatores é a mesma nos oito, com escala em primeiro e componentes
principais em último, mas o fator dominante se divide em dois grupos. Nos quatro modelos que
não são conjunto de árvores o maior efeito é a padronização, positivo, de 0,101 a 0,151. Nos
quatro baseados em árvore o maior efeito é a projeção, negativo, de −0,062 a −0,084: para
eles o pré-processamento decide mais pelo que estraga do que pelo que acrescenta. O encoding
pelo alvo é o fator menor em todos, de 0,001 a 0,011, e o balanceamento por descarte de
maioria é nulo ou levemente negativo em todos.

Lida de frente, a Tabela VII diz que a padronização ajuda os oito, o que contradiz a teoria.
É artefato de o efeito principal mediar as oito células com projeção junto com as oito sem,
e metade do cubo tem projeção, onde padronizar muda o resultado de qualquer modelo.
Separando as duas metades (Tabela VIII), a contradição desaparece.

**Tabela VIII — Efeito da escala sobre a AUC, separado pelas duas metades do cubo.**

| modelo | escala, sem componentes principais | escala, com componentes principais |
|---|---|---|
| árvore | 0,0000 | 0,1245 |
| boosting | 0,0000 | 0,1249 |
| floresta | 0,0000 | 0,1010 |
| bagging | −0,0000 | 0,1372 |
| Naive Bayes | −0,0055 | 0,2513 |
| MLP | 0,0020 | 0,2001 |
| logística | 0,0484 | 0,2542 |
| kNN | 0,0530 | 0,1644 |

Os quatro modelos baseados em árvore dão exatamente zero, até a quarta casa. Não é
coincidência nem sorte de arredondamento: a árvore escolhe limiar numa coluna de cada vez, a
padronização é transformação monótona, e transformação monótona não reordena os pontos de
corte candidatos. O algoritmo não pode enxergar a diferença, e a medição concorda. O Naive
Bayes dá −0,0055 pela mesma espécie de razão, estimando média e variância por coluna. Esses
cinco zeros servem de conferência do cubo inteiro: se a aritmética da ablação estivesse
errada, seria improvável que errasse justo nos casos em que a teoria diz qual número tem de
sair.

Sobram dois modelos para os quais a padronização vale por si, e são os dois que a teoria
aponta: o kNN com 0,053, porque mede distância, e a logística com 0,048, porque o termo de
regularização penaliza coeficientes de colunas em unidades diferentes como se fossem
comparáveis. A MLP, com 0,0020, fica junto dos invariantes, e esse é o resultado que mais
surpreende o que se esperaria de uma rede; ele depende de o termo de regularização ser
reajustado dentro da célula.

**4) Sensibilidade de cada modelo.** A Tabela IX traz a amplitude entre a melhor e a pior
das 16 células, por modelo. É a tradução direta da pergunta sobre para quem o
pré-processamento decide.

**Tabela IX — Amplitude entre a melhor e a pior célula do cubo, por modelo, e distância de
cada extremo à célula de referência.**

| modelo | amplitude | pior célula | melhor célula | reajusta |
|---|---|---|---|---|
| Naive Bayes | 0,2597 | −0,2498 | escala + encoding + seleção | sim |
| logística | 0,2596 | −0,2227 | escala + encoding | sim |
| MLP | 0,2114 | −0,2016 | escala + encoding | sim |
| árvore | 0,1868 | −0,1767 | encoding | sim |
| bagging | 0,1778 | −0,1719 | encoding | não |
| kNN | 0,1737 | −0,1181 | escala + encoding | sim |
| boosting | 0,1631 | −0,1588 | encoding | não |
| floresta | 0,1351 | −0,1219 | escala + encoding | não |

Os oito superam os 0,122 da entrega anterior, de 0,135 na floresta a 0,260 no Naive Bayes. A
pergunta era se aquele número dizia algo sobre o pré-processamento ou só sobre o kNN: diz
sobre o pré-processamento, e era conservador. O kNN, que foi o modelo daquela grade, é o
sexto em sensibilidade aqui, não o primeiro.

Em todos os oito a pior célula está muito mais longe da referência do que a melhor. O melhor
arranjo rende entre 0,004 e 0,056, enquanto o pior custa entre 0,118 e 0,250: o
pré-processamento aqui é muito mais capaz de estragar do que de melhorar, e a melhor célula
dos oito modelos contém encoding pelo alvo, com ou sem padronização junto.

![Fig. 5. Quanto cada modelo se move quando o pré-processamento muda: a barra cinza é o pior arranjo e a azul o melhor, ambos contra a célula de referência.](../../reports/figuras/final/fig-al-sensibilidade.png)

A Fig. 5 é a Tabela IX desenhada em torno do zero, e o que ela mostra de imediato é a
assimetria: as barras do pior arranjo são de duas a quase quarenta vezes mais longas que as
do melhor. O kNN e a logística são os dois únicos casos em que a barra do melhor arranjo tem
tamanho visível, e são os mesmos dois modelos que ganham com padronização por mérito
próprio.

**5) Interações.** A interação que motivou o desenho reaparece nos oito modelos, sem exceção
(Tabela X).

**Tabela X — Custo da projeção em componentes principais, com e sem padronização, e a
interação entre os dois fatores.**

| modelo | projeção sem escala | projeção com escala | interação |
|---|---|---|---|
| floresta | −0,1123 | −0,0113 | 0,1010 |
| kNN | −0,1141 | −0,0027 | 0,1114 |
| árvore | −0,1465 | −0,0220 | 0,1245 |
| boosting | −0,1399 | −0,0150 | 0,1249 |
| bagging | −0,1514 | −0,0141 | 0,1372 |
| MLP | −0,1964 | 0,0017 | 0,1980 |
| logística | −0,2063 | −0,0005 | 0,2059 |
| Naive Bayes | −0,2440 | 0,0128 | 0,2568 |

A projeção custa entre 0,112 e 0,244 sobre matriz não padronizada e praticamente nada sobre
matriz padronizada; em dois modelos o sinal chega a inverter, com ganho pequeno. Na entrega
anterior, com o kNN fixo, os dois números eram 0,065 e 0,002: a direção é a mesma e a
magnitude é maior sob dez folds. A interação é maior que qualquer efeito principal nos oito
modelos, e uma medição de uma etapa por vez teria reportado a média dos dois contextos em
oito casos de oito.

A razão é geométrica e vale para qualquer modelo, o que explica a ausência de exceções: a
componente principal maximiza variância, e sem padronização a variância é dominada pela
coluna de maior amplitude bruta. As primeiras componentes passam a descrever essa coluna em
vez da estrutura dos dados, e o que chega ao modelo já perdeu o sinal — por isso até os
modelos invariantes a escala sofrem, já que o estrago acontece antes deles.

Duas outras famílias de interação passam o critério de força, ambas condicionadas à escala e
ambas pequenas perto da primeira. O balanceamento por descarte de maioria conversa com a
escala em seis modelos: custa até 0,032 sem padronização e quase nada com ela, porque
descartar maioria encolhe o treino e um treino menor pesa mais quando a geometria já está
ruim. O encoding pelo alvo conversa com a escala em seis modelos, trocando de sinal: sem
padronização rende de −0,006 a 0,001, com padronização rende de 0,004 a 0,022. Nenhuma das
duas muda a conclusão, e as duas confirmam que a padronização é o fator que mais condiciona
os outros.

Então a resposta sobre qual técnica teve maior impacto tem duas partes. Em média sobre o
cubo, a padronização. Mas o que de fato move os oito modelos é não aplicar componentes
principais sobre matriz não padronizada, e isso não é um fator, é um par.

**6) O que a entrega anterior já dizia, e que sobrevive a dez folds.** Antes de medir
qualquer coisa nova, refizemos a grade das 144 combinações em dez folds, para saber se as
conclusões daquela entrega dependiam de uma partição em cinco. Rodamos três vezes: a oficial
da entrega anterior, uma de controle com cinco folds nesta máquina, para separar o efeito do
protocolo do efeito do ambiente, e a final em dez folds (Tabela XI).

**Tabela XI — Reexecução da grade de 144 combinações sob três condições.**

| rodada | desvio típico | combinações que empatam com o baseline |
|---|---|---|
| oficial, cinco folds, ambiente anterior | 0,0142 | 105 |
| controle, cinco folds, esta máquina | 0,0143 | 105 |
| final, dez folds | 0,0300 | 129 |

Nenhuma das nove conclusões mudou de sinal. Cinco se mantiveram palavra por palavra. Três
passaram de perde para empata — marcar ausência, descartar maioria e selecionar por
informação mútua — e nos três casos o ganho médio é idêntico até a quarta casa: não foi a
conclusão que mudou, foi a régua que afrouxou com o desvio maior. O ambiente mexeu em
exatamente um caso, o encoding pelo alvo, que passa de vence a empata entre a rodada oficial
e a de controle, com ganho de 0,0074 contra 0,0075. A rodada de controle é o que torna essa
leitura possível: sem ela, comparar a oficial diretamente com a de dez folds teria reportado
quatro conclusões alteradas, atribuindo ao protocolo uma mudança que foi do ambiente.

### D. Robustez

Três checagens repetem a avaliação fora do protocolo principal, para o melhor pipeline de
cada modelo, com o hiperparâmetro escolhido na execução oficial.

**1) Validação temporal.** Treino com os filmes até 2017 e teste com os 1.068 filmes de 2018
em diante. Na entrega anterior essa partição separou combinações que empatavam em validação
cruzada: o baseline caiu de 0,827 para 0,588 de AUC e a melhor combinação de 0,853 para
0,793. A pergunta aqui é se a ordem dos oito modelos sobrevive ao futuro.

![Fig. 6. AUC nos dez folds contra AUC na partição temporal. Todos os modelos ficam abaixo da diagonal.](../../reports/figuras/final/fig-lf-robustez-temporal.png)

**Tabela XII — Validação temporal: treino até 2017, teste de 2018 em diante.**

| modelo | AUC temporal | AUC nos dez folds | otimismo | revocação temporal |
|---|---|---|---|---|
| boosting | 0,824 | 0,882 | 0,058 | 0,555 |
| MLP | 0,816 | 0,877 | 0,060 | 0,318 |
| bagging | 0,815 | 0,883 | 0,067 | 0,460 |
| floresta | 0,815 | 0,884 | 0,069 | 0,500 |
| kNN | 0,815 | 0,871 | 0,056 | 0,358 |
| logística | 0,811 | 0,877 | 0,066 | 0,518 |
| árvore | 0,774 | 0,861 | 0,087 | 0,449 |
| Naive Bayes | 0,772 | 0,853 | 0,081 | 0,617 |

Os oito ficam abaixo da diagonal: os dez folds superestimam a AUC em 0,056 a 0,087, menos
que os 0,137 de otimismo médio medido na entrega anterior. O boosting é o melhor no futuro,
com 0,824, mas seis modelos cabem em 0,013 de AUC, num único conjunto de teste e sem desvio
para dizer se a diferença é real. O que sobrevive é a separação em dois grupos: árvore e
Naive Bayes, os dois excluídos do empate na subseção IV-A, caem mais e ficam quase quatro
pontos abaixo do sexto colocado. A correlação de Spearman entre a ordem temporal e a dos dez
folds é 0,71, com p igual a 0,047. A revocação no corte de 0,5 varia muito mais que a AUC: a
MLP e o kNN encontram só um terço dos sucessos de 2018 em diante.

O teste temporal inclui 2020, em que só 10,2% dos filmes são sucesso porque o limiar vem de
2019, e 2021, com 34,9%. A prevalência do teste fica registrada junto com o resultado para
que a queda de AUC não seja confundida com essa mudança de proporção.

A coluna de dez folds da Tabela XII é recalculada pelo módulo de robustez e difere da Tabela
IV na quarta casa, o bastante para trocar o bagging e o boosting entre si na ordem. Os
valores de dez folds citados fora desta subseção são sempre os da Tabela IV; o otimismo é o
desta, calculado contra a coluna dela.

**2) Troca do corte do alvo.** O mesmo pipeline, nos mesmos dez folds, com o alvo no
percentil 50 e no percentil 90 do ano anterior. Uma conclusão que só valha em P75 é efeito
da definição de sucesso, não do modelo.

![Fig. 7. AUC de cada modelo sob três cortes do alvo.](../../reports/figuras/final/fig-lf-robustez-limiar.png)

**Tabela XIII — AUC por corte do alvo no público do ano anterior.**

| modelo | P50 | P75 | P90 |
|---|---|---|---|
| floresta | 0,826 | 0,884 | 0,909 |
| bagging | 0,825 | 0,883 | 0,910 |
| boosting | 0,828 | 0,882 | 0,908 |
| logística | 0,812 | 0,877 | 0,896 |
| MLP | 0,812 | 0,877 | 0,891 |
| kNN | 0,802 | 0,871 | 0,894 |
| árvore | 0,793 | 0,861 | 0,883 |
| Naive Bayes | 0,781 | 0,853 | 0,871 |

A prevalência vai de 49,3% em P50 a 25,3% em P75 e 10,5% em P90, e a AUC de todos sobe com o
corte: separar os poucos filmes muito acima da mediana é mais fácil que separar a metade de
cima da de baixo. A ordem quase não muda. Os três ensembles ocupam as três primeiras
posições nos três cortes, trocando de lugar entre si por menos de 0,003, e árvore e Naive
Bayes são sempre os dois últimos. A correlação de Spearman entre as ordens é 0,93 entre P50
e P75, 0,88 entre P50 e P90 e 0,95 entre P75 e P90. Com oito modelos a correlação de
Spearman tem pouco poder, e uma correlação alta sem significância é lida como ausência de
evidência de mudança, não como prova de estabilidade.

**3) Ficção e documentário.** Cada filme é previsto pelo modelo do fold em que ele foi
teste, e o acerto é medido separadamente nos dois gêneros. Na entrega anterior a melhor
combinação encontrava 82,6% dos sucessos de ficção e só 11,8% dos de documentário.

![Fig. 8. Acerto por gênero: ficção contra documentário, nos oito modelos.](../../reports/figuras/final/fig-lf-robustez-genero.png)

Na ficção, 1.627 filmes com 35,6% de sucesso, a AUC vai de 0,832 no Naive Bayes a 0,867 no
bagging, e a revocação de 63,7% no kNN a 84,3% na logística. No documentário, 908 filmes com
5,6% de sucesso, nenhum modelo encontra mais de 10%: a logística acerta 9,8% e o Naive Bayes
7,8%; bagging, floresta, kNN e MLP acertam 2,0%, um filme em cada cinquenta. A AUC no
documentário, de 0,631 a 0,732, mostra que os modelos ainda ordenam os documentários um
pouco melhor que o acaso, mas quase nunca os colocam acima de 0,5. A fraqueza da entrega
anterior não era do kNN: ela se repete nos oito modelos.

### E. Interpretabilidade

**1) Importância por permutação.** Em cada fold externo, o modelo ajustado no treino é
avaliado no teste com os valores de um atributo embaralhados entre os filmes; a queda de AUC
é a dependência do modelo naquele atributo [28]. A conta é feita nas 18 colunas originais, então
a distribuidora conta uma vez, tenha virado uma coluna ou oitenta, e vale igual para os oito
modelos, inclusive kNN e MLP, que não têm importância própria. Atributos correlacionados
dividem a importância entre si [29]: embaralhar a contagem de filmes anteriores da direção pouco
custa se a experiência da direção, que diz quase o mesmo, continua intacta.

![Fig. 9. Importância por permutação: queda média de AUC ao embaralhar cada atributo, por modelo.](../../reports/figuras/final/fig-lf-importancia.png)

Distribuidora e gênero são os dois primeiros em todos os modelos; a distribuidora é o
primeiro em sete e o segundo no Naive Bayes. Embaralhar a distribuidora custa de 0,029 no
Naive Bayes a 0,156 na árvore. O histórico da distribuidora é terceiro ou quarto em todos, e
esses três são os únicos entre os cinco primeiros nos oito modelos. Ano e histórico da
direção vêm em seguida na maioria; a exceção é o Naive Bayes, para quem o ano não importa,
em décimo quarto, e a unidade da federação importa, em quarto. Os atributos de fomento e o
porte da distribuidora custam menos de 0,002 em quase todos os modelos: o que eles informam
está, ao menos em parte, na distribuidora e na origem do fomento. A árvore é a mais
concentrada, com 0,156 só na distribuidora, e os ensembles espalham a dependência por mais
atributos.

**2) A árvore desenhada.** A Fig. 10 mostra os três primeiros níveis da árvore de decisão
com o hiperparâmetro escolhido, ajustada na base inteira só para ser lida; as regras até o
sexto nível vão em arquivo de texto. Os valores de distribuidora, gênero, unidade da
federação e origem do fomento nos cortes são os do encoding pelo alvo, ou seja, a proporção
de sucesso da categoria estimada no treino, e os históricos estão em logaritmo de base dez
do público.

![Fig. 10. Os três primeiros níveis da árvore de decisão ajustada na base inteira.](../../reports/figuras/final/fig-lf-arvore.png)

A árvore escolhida tem profundidade máxima 10 e pelo menos 50 filmes por folha. O primeiro
corte é a distribuidora: 76% dos filmes têm distribuidora com proporção de sucesso estimada
até 0,44, e entre eles só 11% são sucesso; do outro lado, 70% são sucesso. O corte seguinte
é o gênero, e o grupo de gênero com proporção de sucesso até 0,21, na prática o
documentário, vai para fracasso mesmo com distribuidora forte, com 2,1% dos filmes e 15% de
sucesso. Os ramos de sucesso passam pelo histórico da direção e da produtora; o nó mais
puro, com 92% de sucesso, reúne as distribuidoras de proporção acima de 0,71 com direção de
histórico alto. Do lado das distribuidoras fracas, a origem do fomento e o número de filmes
que a distribuidora já lançou separam os poucos sucessos.

**3) Coeficientes da logística.** Com as colunas padronizadas, o módulo de cada coeficiente
é o efeito de um desvio-padrão do atributo na chance de sucesso, mantidos os outros. Somados
por atributo, eles dão uma segunda ordem de importância, a de um modelo que não vê
interação. Onde ela concorda com a permutação dos modelos de árvore, o sinal é aditivo e
simples; onde discorda, as árvores estão usando interação ou limiar.

![Fig. 11. Coeficientes da logística contra importância por permutação, atributo a atributo.](../../reports/figuras/final/fig-lf-logistica-vs-permutacao.png)

Os quatro maiores coeficientes, somados por atributo, são distribuidora com 0,66, gênero com
0,59, histórico da distribuidora com 0,41 e ano com 0,29, a mesma ordem da permutação média.
Em todos os oito modelos, quatro dos cinco atributos mais importantes coincidem com os cinco
primeiros da logística. A correlação de Spearman entre a importância por permutação e os
coeficientes vai de 0,96 na própria logística e 0,95 na MLP a 0,64 no kNN e 0,49 no Naive
Bayes, todas com p abaixo de 0,05. A concordância cai nos modelos de árvore e cai mais no
kNN e no Naive Bayes, e a diferença está nos atributos de importância pequena: a experiência
da direção tem coeficiente de 0,21, o sexto maior, e quase nenhuma importância fora da
logística. O sinal principal é aditivo e os modelos concordam sobre ele; o que as árvores
fazem de diferente está na cauda, em interação e limiar com atributos que pesam pouco.

A permutação diz em que o modelo se apoia, não o que faz um filme ter público. A
concordância entre as duas técnicas fortalece a evidência de relevância preditiva da
distribuidora e do gênero, mas não comprova causalidade.

### F. Custo computacional

A Tabela XIV traz o tempo de parede da execução oficial, somado nos dez folds externos, com
busca, ajuste final e predição medidos separadamente, para o melhor pipeline de cada modelo.

**Tabela XIV — Custo em segundos, somado nos dez folds externos da execução oficial.**

| modelo | busca | ajuste final | predição |
|---|---|---|---|
| Naive Bayes | 17,3 | 0,24 | 0,17 |
| logística | 35,4 | 0,37 | 0,22 |
| árvore | 142,1 | 0,19 | 0,11 |
| boosting | 181,6 | 1,50 | 0,18 |
| MLP | 193,9 | 2,14 | 0,10 |
| kNN | 215,6 | 0,22 | 0,29 |
| floresta | 860,7 | 5,27 | 0,36 |
| bagging | 1.177,5 | 8,24 | 0,52 |

A busca inteira levou cerca de 47 minutos, e floresta e bagging respondem por 72% dela. O
boosting, que empata com a floresta em AUC e é o melhor no teste temporal, custa um quinto
da busca da floresta e menos de um terço do ajuste, porque a busca dele sorteia 30 pontos em
vez de percorrer a grade e a versão com histogramas acelera cada ajuste. A logística, a sete
milésimos de AUC da floresta, custa 4% da busca dela. A predição não pesa em nenhum: menos
de um segundo para os cerca de 2.600 filmes.

Uma segunda medição, controlada, compara os oito sem paralelismo, cada modelo com o
pré-processamento que declara e o hiperparâmetro que a execução oficial escolheu. Nela o
ajuste médio por fold vai de 0,032 segundo no kNN a 1,342 no bagging, fator de 27 entre o
mais caro e o mais barato, e a predição mais cara custa 0,084 segundo por mil filmes. Sobre
2.590 filmes nenhum dos oito é inviável, e o argumento de custo só passaria a morder numa
base ordens de grandeza maior; o que a medição sustenta é comparação relativa, não
eliminação.

![Fig. 12. AUC contra custo de ajuste. Quem está embaixo e à direita não se paga.](../../reports/figuras/final/fig-al-custo.png)

Os dois perfis opostos aparecem nessa medição controlada. O kNN é o modelo com a menor
fração do tempo no ajuste, 59%, e o que mais custa por mil predições; a MLP é o oposto, com
97% no ajuste. A correção que a medição impõe é que o kNN não fica em 0% de ajuste, como a
frase sobre ele não ajustar nada faria esperar: ajustar o kNN é ajustar o pipeline inteiro,
e o encoding e a padronização têm de ser estimados no treino como qualquer outro passo. O
que ele não faz é aprender parâmetro de modelo.

Duas ressalvas de medição. O tempo de parede numa máquina só, sem isolamento, compara
modelos apenas dentro da mesma rodada. E o primeiro fold paga o aquecimento: no boosting ele
custou 2,79 segundos contra cerca de 0,55 nos outros nove, o que puxa a média de 0,563 de
mediana para 0,779. A ordem dos modelos não muda, mas o número do boosting é o menos estável
da tabela.

Dois números da entrega anterior entram aqui porque mudam a leitura: o custo do
pré-processamento é dominado pelo encoding por uma coluna por categoria, 2,21 segundos
contra 1,02 do encoding pelo alvo, e pela seleção por informação mútua, 2,60 contra 0,76 sem
reduzir, enquanto a normalização, que é a etapa que decide o resultado, separa a opção mais
cara da mais barata por 0,42 segundo. A etapa que mais rende é quase de graça, e as duas
mais caras não rendem.

### G. Análise dos resultados

Esta subseção não repete tabela. Ela explica por que o resultado tem a forma que tem,
relacionando as propriedades de cada algoritmo às características da base.

**1) As características da base que decidem.** Quatro propriedades medidas nas entregas
anteriores, e é contra elas que o desempenho de cada algoritmo é interpretado.

O alvo é um corte numa lei de potência. O público segue distribuição de cauda muito longa, e
o rótulo vem de um limiar. A fronteira de decisão não é uma região natural dos dados, é um
corte imposto sobre uma variável contínua assimétrica: filmes logo abaixo e logo acima do
limiar são quase idênticos nos atributos, e nenhum algoritmo pode separá-los. Existe um teto
de acerto que não é culpa do modelo.

A prevalência é de 25,3%, e o desbalanceamento não é onde se esperava. É moderado, não
extremo, e foi o que fez as técnicas de balanceamento renderem tão pouco: sintetizar minoria
custou 0,0083 de AUC e descartar maioria custou 0,0014 na entrega anterior, e o descarte
aparece como nulo ou levemente negativo nos oito modelos da Tabela VII. Não há classe rara a
resgatar; há um corte difícil.

As escalas são incomparáveis entre colunas — ano, contagens com cauda longa, indicadores
binários —, e é a propriedade que explica o maior efeito isolado da grade inteira. E a
dimensão é baixa: 18 atributos de origem, 84 colunas no pior caso do encoding, o que explica
por que reduzir dimensão não ajudou ninguém, já que a base não tem o problema que a projeção
e a seleção resolvem.

**2) O vencedor venceu por algoritmo ou por pipeline?** O cruzamento entre a posição na
Tabela IV e a amplitude da Tabela IX responde. Modelo bem colocado e pouco sensível ao
pré-processamento venceu por mérito próprio; modelo bem colocado e muito sensível venceu
acompanhado.

As duas ordens andam juntas: a correlação de postos entre posição e amplitude é 0,71, com p
igual a 0,047. Quem está no topo é quem menos depende do pré-processamento. A floresta vence
sendo o modelo que menos se move quando a grade muda, com amplitude de 0,135, e o Naive
Bayes fica em último sendo o que mais se move, com 0,260. O vencedor venceu por algoritmo,
não por pipeline.

Há uma ressalva que empurra na direção contrária e por isso vale citar: os três modelos de
menor amplitude — floresta, boosting e bagging — são exatamente os três que entram na
ablação com hiperparâmetro congelado. Congelar não encolhe a amplitude, aumenta, porque o
modelo que não se reajusta cai mais na célula hostil. A amplitude pequena deles foi medida
apesar desse handicap, então o resultado é conservador, não inflado.

**3) Os métodos sensíveis à escala se separaram dos invariantes?** É a previsão que as
propriedades da base autorizam: kNN e MLP dependem da geometria do espaço e deveriam
aparecer no topo da sensibilidade; árvores e ensembles de árvore decidem por limiar numa
coluna de cada vez e deveriam aparecer embaixo. A medição confirma no fator de que a
previsão falava e desmente no agregado, e é a diferença entre as duas leituras que
interessa.

No efeito da escala com a projeção desligada, que é a condição em que a previsão faz
sentido, a separação é exata: árvore, boosting e floresta dão 0,0000, o bagging dá −0,0000 e
o Naive Bayes dá −0,0055, enquanto o kNN dá 0,0530 e a logística 0,0484. A previsão não só
se confirma como acerta o valor. Na amplitude total, não: a MLP aparece em sexto lugar de
sensibilidade e o kNN em terceiro, quando a previsão os colocava no topo, e quem está no
topo é o Naive Bayes, que é dos invariantes a escala. O motivo é que a amplitude não mede
escala: ela mede a distância entre a melhor e a pior célula, e a pior célula é a mesma para
os oito, projeção sobre matriz não padronizada. Esse arranjo estraga qualquer modelo porque
o estrago acontece antes do modelo. A amplitude mede, para todos, a profundidade do mesmo
buraco.

A lição é que sensível ao pré-processamento não é uma grandeza só. O kNN é muito sensível à
escala e pouco sensível ao resto; o Naive Bayes é indiferente à escala e desaba na projeção.
Um número único por modelo esconde os dois fatos.

**4) O que o empate está dizendo?** Vários modelos indistinguíveis entre si, sobre uma base
de 2.590 filmes com dezoito atributos pré-estreia, é resultado substantivo e não falta de
resultado: sugere que o teto está nos atributos disponíveis, não na escolha do algoritmo [30]. A
interpretabilidade reforça a leitura, porque os oito modelos se apoiam nos mesmos três
atributos e falham no mesmo lugar, o documentário.

**5) O vencedor temporal não é o mesmo.** A pergunta estava posta na introdução e a
validação temporal respondeu: o vencedor muda. Treinando em 1.522 filmes dos anos iniciais e
testando nos 1.068 seguintes, a floresta, que tem a maior AUC nos dez folds, cai para quarta,
e o boosting, que era segundo por AUC média e primeiro por posto médio, assume. A troca
acontece dentro do bloco que o pós-teste já não separava: os seis primeiros ficam em 0,0127
de AUC uns dos outros na partição temporal, a mesma estreiteza que os separava por 0,012 nos
dez folds, e a correlação de postos entre as duas partições fica entre 0,67 e 0,71 conforme
a coluna de dez folds usada, pela divergência de quarta casa registrada na subseção IV-D.
Quem foi declarado indistinguível continua indistinguível, só que embaralhado numa ordem
diferente. O que o Nemenyi conseguiu separar não se mexeu: a árvore e o Naive Bayes são os
dois últimos nas duas partições, com folga de 0,037 para o sexto colocado.

O otimismo é real e é menor do que o medido na entrega anterior. Entre as duas partições
cada modelo perde de 0,056 a 0,087 de AUC, média de 0,068, contra 0,137 medidos em doze
combinações de pré-processamento, incluindo um baseline que desabou de 0,827 para 0,588. Os
dois números não se contradizem: aquele media a queda média de uma grade inteira, com
arranjos ruins dentro, e este mede a queda dos oito modelos, cada um com o pipeline que a
execução oficial escolheu. Escolher bem o pré-processamento reduz o otimismo pela metade, e
não o elimina.

**6) Custo e escolha.** O custo não decide nada nesta base, mas o cruzamento com o
desempenho é desconfortável para os três primeiros colocados. A floresta custa treze vezes o
que custa a logística e empata com ela pelo pós-teste; o bagging é o mais caro dos oito e
também empata. Se o critério fosse acerto por segundo gasto, a escolha seria a logística,
que ainda entrega coeficientes legíveis. Se a decisão tivesse de ser tomada hoje, o boosting
e a logística são os candidatos: o primeiro por liderar a partição que se parece com o uso
real, a segunda por ficar a 0,013 dele custando bem menos e sendo o único dos dois que se
lê.

**7) Limites desta análise.** Quatro, e estão aqui porque são reais. O k-fold aleatório é
otimista, e todo número desta seção vive dentro desse viés: o ranking é válido como
comparação entre modelos sobre o mesmo protocolo, não como estimativa do acerto que se
obteria prevendo o próximo ano. Os folds não são blocos independentes, compartilham cerca de
90% do treino, e o Friedman supõe independência, de modo que diferença significativa por
margem estreita é sugestiva, não conclusiva. Três dos oito modelos entram na ablação com
hiperparâmetro congelado, e para eles o efeito medido de cada técnica é limite superior. E o
pré-processamento da MLP é herdado de uma grade medida com o kNN, suposição declarada que a
ablação testou: a MLP não ganha com padronização por mérito próprio, de modo que a herança
não se confirmou no ponto em que mais se esperava dela.

## V. Conclusões

O objetivo posto na introdução era saber se dá para prever, antes da estreia, quais filmes
brasileiros encontram plateia, e identificar entre oito classificadores uma abordagem que
equilibre desempenho, robustez, interpretabilidade e custo. As três perguntas foram
respondidas, e as respostas são de grupos, não de vencedor único.

**Nenhum modelo vence sozinho.** A floresta tem a maior AUC média nos dez folds, 0,883, e o
boosting o melhor posto médio, mas seis dos oito modelos — os três ensembles, a logística, a
MLP e o kNN — não se distinguem pelo pós-teste de Nemenyi. O que o teste sustenta é que os
ensembles e a logística superam o Naive Bayes e que floresta e boosting superam a árvore
isolada. Com 2.590 filmes e dezoito atributos conhecidos antes da estreia, uma AUC de 0,88
mostra que a pergunta tem resposta parcial: os modelos ordenam bem os filmes, e com 10% de
falsos positivos os ensembles já encontram 71% dos sucessos.

**A ordem sobrevive ao futuro e à troca do alvo, em grupos.** Treinando até 2017 e testando
de 2018 em diante, o boosting é o melhor, com AUC 0,824, seguido de perto por MLP, bagging,
floresta, kNN e logística, todos a 0,013 dele; árvore e Naive Bayes ficam de novo por
último, perto de 0,77. O otimismo dos dez folds, de 0,056 a 0,087 conforme o modelo, é menor
que o medido na entrega anterior, mas é real e atinge todos. Trocando o alvo para P50 ou
P90, os três ensembles continuam nas três primeiras posições e árvore e Naive Bayes nas duas
últimas. A conclusão estável é a de grupos — ensembles no topo, um grupo intermediário de
logística, MLP e kNN, árvore e Naive Bayes atrás — e não a de um vencedor; com diferenças de
centésimos e um único teste temporal, a escolha entre floresta e boosting não é decidida
pelos dados. O boosting tem a seu favor o melhor resultado temporal e um quinto do custo de
busca da floresta, e a logística, a sete milésimos da floresta nos dez folds, custa 4% dela
e é a única que entrega coeficientes legíveis.

**O pré-processamento pesa mais que a escolha do modelo.** Entre a melhor e a pior
combinação do cubo fatorial, a AUC varia 0,135 na floresta e 0,260 no Naive Bayes, contra
0,030 entre o primeiro e o oitavo colocado nos dez folds. O fator dominante não é a
normalização: é não submeter matriz não padronizada à projeção em componentes principais. E
o efeito da normalização não se repete fora do kNN. Com a projeção desligada, os quatro
modelos baseados em árvore dão exatamente 0,0000 e o Naive Bayes −0,0055, enquanto a MLP,
com 0,0020, fica junto dos invariantes; sobram o kNN, com 0,053, e a logística, com 0,048. A
expectativa herdada da entrega anterior, de que a escala decide para kNN e MLP, vale para o
kNN e para a logística, não para a MLP.

**Todos os modelos se apoiam nos mesmos três atributos.** Distribuidora, gênero e histórico
da distribuidora estão entre os cinco mais importantes por permutação nos oito modelos, e
são também os três maiores coeficientes da logística. O sucesso de público, nesta base, é
antes de tudo uma questão de quem distribui e de que gênero é o filme; os atributos de
fomento acrescentam pouco ao que a distribuidora já diz. Por isso os modelos falham no mesmo
lugar: no documentário, com 5,6% de sucesso, nenhum encontra mais de 10% dos sucessos,
contra 64% a 84% na ficção.

### A. Limitações

**O que a base não tem.** Duração, orçamento e valor do fomento não estão publicados em
fonte aberta, e o fomento entra como presença e contagem de contratos, não como dinheiro.
Também não há data de estreia nem salas na primeira semana, e por isso o número de salas,
que seria o atributo mais informativo, ficou de fora: o campo disponível é o máximo atingido
durante a carreira, em parte consequência do sucesso.

**O protocolo principal é otimista.** Os dez folds misturam anos, e um filme de 2015 pode
ser previsto por um modelo que viu 2019. Os históricos só olham para trás, mas o ambiente de
mercado de um período é compartilhado entre treino e teste. A checagem temporal mede esse
otimismo e não o elimina, e o hiperparâmetro usado nela foi escolhido com todos os anos.

**Os folds não são independentes.** Dois treinos de dez folds compartilham cerca de 89% dos
filmes, e o teste de Friedman supõe blocos independentes; o valor-p é otimista e resultados
perto do limiar são lidos como indefinidos.

**O alvo é uma convenção.** Sucesso é estar no quartil superior da coorte do ano anterior. O
limiar emprestado de outro ano faz a proporção de sucessos variar de 10,2% em 2020 a 34,9%
em 2021, e nada no alvo diz se um filme pequeno superou a expectativa de quem o financiou.

**Documentário.** Quase nenhum documentário é sucesso pelo corte P75, e nenhum dos oito
modelos encontra mais de 10% deles. Um único alvo para os dois gêneros favorece o que é
comum na classe positiva.

**Importância não é causa.** A permutação diz em que o modelo se apoia, não o que faz um
filme ter público, e atributos correlacionados dividem a importância entre si.

### B. Trabalhos futuros

Data de estreia e salas na primeira semana, que a bilheteria diária da ANCINE traria a
partir de 2014 e permitiria separar a decisão comercial da estreia do desempenho. Validação
temporal com janela deslizante, treinando até o ano t e testando em t + 1 para todo t, para
ter desvio também no protocolo temporal. Alvo contínuo, por regressão sobre o logaritmo do
público ou sobre a participação do filme no público do ano, sem corte arbitrário. Alvo ou
modelo por gênero, para que documentário não seja avaliado pela régua da ficção. Calibração
das probabilidades dos ensembles, se o uso for priorizar uma lista de projetos e não só
ordená-los. E a duração dos filmes, assim que houver fonte aberta acessível para ela.

## Referências

[1] AGÊNCIA NACIONAL DO CINEMA (ANCINE). *Listagem dos filmes brasileiros lançados
comercialmente em salas de exibição, 1995 a 2024*. Observatório Brasileiro do Cinema e do
Audiovisual. Dados abertos.

[2] COVER, T.; HART, P. Nearest neighbor pattern classification. *IEEE Transactions on
Information Theory*, v. 13, n. 1, p. 21–27, 1967.

[3] AGGARWAL, C.; HINNEBURG, A.; KEIM, D. On the surprising behavior of distance metrics in
high dimensional space. In: *International Conference on Database Theory*, 2001.

[4] BISHOP, C. M. *Pattern Recognition and Machine Learning*. New York: Springer, 2006.

[5] HASTIE, T.; TIBSHIRANI, R.; FRIEDMAN, J. *The Elements of Statistical Learning*. 2. ed.
New York: Springer, 2009.

[6] ROSENBLATT, F. The perceptron: a probabilistic model for information storage and
organization in the brain. *Psychological Review*, v. 65, n. 6, p. 386–408, 1958.

[7] RUMELHART, D.; HINTON, G.; WILLIAMS, R. Learning representations by back-propagating
errors. *Nature*, v. 323, p. 533–536, 1986.

[8] BREIMAN, L.; FRIEDMAN, J. H.; OLSHEN, R. A.; STONE, C. J. *Classification and Regression
Trees*. Belmont: Wadsworth, 1984.

[9] BREIMAN, L. Bagging predictors. *Machine Learning*, v. 24, n. 2, p. 123–140, 1996.

[10] HO, T. K. The random subspace method for constructing decision forests. *IEEE
Transactions on Pattern Analysis and Machine Intelligence*, v. 20, n. 8, p. 832–844, 1998.

[11] BREIMAN, L. Random forests. *Machine Learning*, v. 45, n. 1, p. 5–32, 2001.

[12] FRIEDMAN, J. H. Greedy function approximation: a gradient boosting machine. *Annals of
Statistics*, v. 29, n. 5, p. 1189–1232, 2001.

[13] KE, G. et al. LightGBM: a highly efficient gradient boosting decision tree. In:
*Advances in Neural Information Processing Systems 30*, 2017.

[14] LITTLE, R. J. A.; RUBIN, D. B. *Statistical Analysis with Missing Data*. 3. ed.
Hoboken: Wiley, 2019.

[15] MICCI-BARRECA, D. A preprocessing scheme for high-cardinality categorical attributes in
classification and prediction problems. *ACM SIGKDD Explorations*, v. 3, n. 1, p. 27–32,
2001.

[16] CHAWLA, N. V.; BOWYER, K.; HALL, L.; KEGELMEYER, W. SMOTE: synthetic minority
over-sampling technique. *Journal of Artificial Intelligence Research*, v. 16, p. 321–357,
2002.

[17] HE, H.; GARCIA, E. A. Learning from imbalanced data. *IEEE Transactions on Knowledge
and Data Engineering*, v. 21, n. 9, p. 1263–1284, 2009.

[18] LEMAÎTRE, G.; NOGUEIRA, F.; ARIDAS, C. K. Imbalanced-learn: a Python toolbox to tackle
the curse of imbalanced datasets in machine learning. *Journal of Machine Learning
Research*, v. 18, n. 17, p. 1–5, 2017.

[19] KOHAVI, R. A study of cross-validation and bootstrap for accuracy estimation and model
selection. In: *International Joint Conference on Artificial Intelligence*, 1995.

[20] CAWLEY, G.; TALBOT, N. On over-fitting in model selection and subsequent selection bias
in performance evaluation. *Journal of Machine Learning Research*, v. 11, p. 2079–2107,
2010.

[21] BERGSTRA, J.; BENGIO, Y. Random search for hyper-parameter optimization. *Journal of
Machine Learning Research*, v. 13, p. 281–305, 2012.

[22] PEDREGOSA, F. et al. Scikit-learn: machine learning in Python. *Journal of Machine
Learning Research*, v. 12, p. 2825–2830, 2011.

[23] FAWCETT, T. An introduction to ROC analysis. *Pattern Recognition Letters*, v. 27, n.
8, p. 861–874, 2006.

[24] FRIEDMAN, M. The use of ranks to avoid the assumption of normality implicit in the
analysis of variance. *Journal of the American Statistical Association*, v. 32, n. 200, p.
675–701, 1937.

[25] NEMENYI, P. *Distribution-free multiple comparisons*. Tese de doutorado, Princeton
University, 1963.

[26] DEMŠAR, J. Statistical comparisons of classifiers over multiple data sets. *Journal of
Machine Learning Research*, v. 7, p. 1–30, 2006.

[27] DIETTERICH, T. Approximate statistical tests for comparing supervised classification
learning algorithms. *Neural Computation*, v. 10, n. 7, p. 1895–1923, 1998.

[28] FISHER, A.; RUDIN, C.; DOMINICI, F. All models are wrong, but many are useful: learning
a variable's importance by studying an entire class of prediction models simultaneously.
*Journal of Machine Learning Research*, v. 20, n. 177, p. 1–81, 2019.

[29] STROBL, C. et al. Bias in random forest variable importance measures: illustrations,
sources and a solution. *BMC Bioinformatics*, v. 8, n. 25, 2007.

[30] ABU-MOSTAFA, Y.; MAGDON-ISMAIL, M.; LIN, H.-T. *Learning from Data*. AMLBook, 2012.
