# 4.4 · Análise dos resultados

> Dona: Ana Raquel · Orçamento: parte das páginas da §4
>
> **Estado: esqueleto.** Lacunas marcadas com `«falta: … ← arquivo»`.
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

«falta: ordem final dos oito modelos ← `reports/final/analise/tabela_modelos.csv`»
«falta: grupos indistinguíveis ← `nemenyi.csv`»

A leitura segue três perguntas, nesta ordem.

**O vencedor venceu por algoritmo ou por pipeline?** Cruzamento da posição na §4.1 com a
amplitude da §4.3. Modelo bem colocado e pouco sensível ao pré-processamento venceu por
mérito próprio; modelo bem colocado e muito sensível venceu acompanhado, e a frase do
relatório tem de dizer de quanto foi a ajuda.

«falta: o cruzamento posição × sensibilidade ← `tabela_modelos.csv` + `ablacao_sensibilidade.csv`»

**Os métodos sensíveis à escala se separaram dos invariantes?** É a previsão que as
propriedades da base autorizam: kNN e MLP dependem da geometria do espaço e devem aparecer
no topo da tabela de sensibilidade; árvores e ensembles de árvore decidem por limiar numa
coluna de cada vez e devem aparecer embaixo. Se a medição desmentir, a explicação muda — e é
aí que a seção fica interessante, não onde ela confirma.

«falta: confirma ou desmente, com os números ← `ablacao_efeitos.csv`»

**O que o empate está dizendo?** Vários modelos indistinguíveis entre si, sobre uma base de
2.590 filmes com dezoito atributos pré-estreia, é resultado substantivo e não falta de
resultado: sugere que o teto está nos atributos disponíveis, não na escolha do algoritmo.

## Custo computacional

«falta: tabela de custo por modelo ← `reports/final/analise/custo_modelos.csv`»
«falta: figura ← `reports/figuras/final/fig-al-custo.png`»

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

**Seis dos oito modelos entram na ablação com hiperparâmetro congelado.** Para eles o efeito
medido de cada técnica é limite inferior.

**O pré-processamento da MLP é herdado de uma grade medida com o kNN.** É suposição
declarada. A ablação a testa, e a §4.3 reporta se ela se sustentou.

## A conclusão que depende da Pessoa 3

Se o modelo que vence em 10 folds não for o que vence na validação temporal, essa é a
conclusão mais interessante do trabalho — significa que parte do ranking desta seção é
artefato de embaralhar anos, e que a escolha de modelo para uso real deveria ser outra. A
§5 fecha esse ponto com os números da robustez; esta seção deixa a pergunta posta e os dois
números que a tornam plausível.

«falta: o vencedor temporal é o mesmo? ← §5, Pessoa 3»
