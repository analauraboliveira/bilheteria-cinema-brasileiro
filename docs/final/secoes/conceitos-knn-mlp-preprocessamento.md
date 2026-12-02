# Conceitos · kNN, MLP e as técnicas de pré-processamento

> Dona: Ana Raquel · Orçamento: parte das páginas de Conceitos
>
> Nada aqui depende da execução final. Os números citados vêm da Entrega 2, de
> `reports/e2/analise_efeitos.csv` e `reports/e2_10fold/comparacao_veredito.csv`.

## C.1 · k-vizinhos mais próximos

O kNN não ajusta modelo. O ajuste guarda a base de treino, e a decisão acontece na
predição: dado um filme novo, o algoritmo mede a distância dele a todos os filmes de treino,
toma os k mais próximos e devolve a classe majoritária entre eles. Não há parâmetro
estimado, não há função de perda minimizada, não há superfície de decisão escrita em forma
fechada — a fronteira é o que a vizinhança local produzir. É o que se chama de método
baseado em instância, e a consequência prática é que **o custo migra do treino para a
predição**: ajustar é instantâneo, prever é caro e cresce com o tamanho da base.

Três escolhas definem o algoritmo, e as três entraram na busca.

**O número de vizinhos.** É o controle de viés e variância em forma explícita. Com k = 1 a
previsão é a do filme mais parecido, e basta um rótulo ruidoso para errar — variância alta,
viés baixo. Com k grande a previsão converge para a proporção da região inteira, e numa base
com 25,3% de positivos o voto da maioria começa a devolver "fracasso" em quase toda parte —
viés alto, variância baixa. A faixa testada vai de 1 a 51, **só valores ímpares**: com duas
classes, k par admite empate, e o desempate do scikit-learn é a ordem dos rótulos, não uma
decisão de modelagem. O limite superior não é arbitrário: 51 vizinhos sobre o menor treino
possível da grade ainda é uma fração pequena da base, e é onde a curva já achatou.

**O peso do voto.** Uniforme, todo vizinho conta igual; por distância, cada vizinho pesa o
inverso da sua distância. O peso por distância devolve parte da resolução que o k grande
tira, porque o vizinho distante que entrou só para completar a contagem deixa de valer tanto
quanto o vizinho colado. Os dois entraram na grade porque qual deles vence depende de quão
densa é a vizinhança, e isso é propriedade dos dados, não do algoritmo.

**A métrica.** Euclidiana e Manhattan. A euclidiana soma os quadrados das diferenças e por
isso é dominada pela coluna em que a diferença é maior; a Manhattan soma os valores
absolutos e distribui a influência entre as colunas. Em espaço de dimensão alta a Manhattan
costuma degradar mais devagar, e a nossa matriz chega a 84 colunas com one-hot — motivo
suficiente para medir as duas em vez de supor.

A propriedade que mais importa para este trabalho é que **a distância não tem unidade**. O
algoritmo soma diferenças de colunas que medem coisas incomparáveis: o ano vai de 1996 a
2024, a contagem de filmes anteriores da distribuidora vai de 0 a 179, os indicadores de
fomento valem 0 ou 1. Sem correção de escala, a coluna de maior amplitude decide quem é
vizinho e as demais viram ruído. Não é previsão teórica: a Entrega 2 mediu, e a
padronização rende **+0,0405 de AUC** sobre não normalizar, o maior efeito isolado de
qualquer etapa do pipeline.

## C.2 · Perceptron de múltiplas camadas

A MLP é o Perceptron empilhado. Cada unidade faz exatamente o que o Perceptron faz — soma
ponderada das entradas mais um termo constante, seguida de uma função de ativação — e a
camada seguinte recebe como entrada a saída da anterior. O que torna o empilhamento útil é a
**não-linearidade no meio**: sem ela, uma camada linear sobre outra camada linear continua
sendo uma transformação linear, e a rede inteira colapsa num Perceptron só, com mais
parâmetros e nenhuma capacidade a mais. Os pesos são ajustados por descida de gradiente, com
o erro propagado da saída para trás.

Ao contrário do kNN, a MLP **tem** função de perda e **tem** parâmetros estimados. Isso
inverte o perfil de custo: o treino é caro e iterativo, a predição é uma sequência de
multiplicações de matriz e é barata. Também introduz um modo de falha que o kNN não tem — o
treino pode simplesmente não convergir dentro do orçamento de épocas, e isso é resultado a
reportar, não aviso a silenciar.

Quatro hiperparâmetros entraram na busca.

**A arquitetura** — quantas camadas e quantas unidades em cada. É o tamanho do espaço de
hipóteses: mais unidades, mais funções representáveis, mais risco de decorar. Testamos oito
arquiteturas, de uma camada de 16 unidades a duas camadas de 128 e 64. O teto é deliberado:
com 2.331 filmes no treino de cada fold, uma rede larga tem mais pesos do que exemplos.

**O termo de regularização.** Penaliza a soma dos quadrados dos pesos e empurra a rede para
soluções mais suaves. Cumpre, por outro mecanismo, o mesmo papel que o k cumpre no kNN: os
dois movem o compromisso entre viés e variância. A diferença é onde atuam — o k muda
*quantos vizinhos votam*, o termo de regularização muda *quanto os pesos podem crescer*. Um
restringe a decisão, o outro restringe a hipótese. A faixa varre sete ordens de grandeza,
porque o valor adequado depende da escala dos gradientes e não se adivinha.

**A taxa de aprendizado inicial.** Controla o tamanho do passo da descida de gradiente.
Passo grande demais oscila e não assenta; passo pequeno demais não chega ao mínimo dentro do
orçamento de épocas. Cinco valores, de 0,0001 a 0,01.

**A parada antecipada.** Reserva parte do treino para validação e interrompe quando o erro
nessa parte para de cair. Entrou como opção ligada **e** desligada, porque ela troca dados
de treino por um critério de parada, e com 2.331 exemplos essa troca não é obviamente boa.

A busca aqui **não** é exaustiva. O produto cartesiano desses quatro eixos com as duas
opções de balanceamento dá 1.120 pontos, e cada ponto custa um treino iterativo — contra os
208 pontos do kNN, em que ajustar é guardar a base. Rodar 1.120 ajustes dentro de cada fold
de uma validação aninhada não cabe no orçamento da entrega. Usamos **busca aleatória com 25
sorteios**, e a justificativa não é só custo: quando poucos eixos dominam o resultado, a
busca aleatória cobre melhor a faixa de cada eixo que uma grade do mesmo tamanho, porque a
grade repete valores dos eixos irrelevantes.

A MLP herda o pré-processamento de uma grade medida com o kNN, e isso é **suposição
declarada, não medição**. A suposição é defensável — os dois são métodos sensíveis à escala,
um porque mede distância, o outro porque o gradiente de uma coluna de amplitude grande
domina a atualização dos pesos — mas é suposição. A ablação da §4.3 existe, entre outras
coisas, para testá-la.

## C.3 · As técnicas de pré-processamento

O pipeline tem cinco etapas, nesta ordem: **ausentes → encoding → normalização → redução →
balanceamento → modelo**. A ordem não é convenção, é dependência. Encoding precisa de
colunas sem buraco. Normalização precisa de matriz numérica, que só existe depois do
encoding. Redução precisa de escala comparável, sob pena de a primeira componente principal
ser a coluna de maior variância bruta. Balanceamento vem por último porque altera as linhas,
não as colunas, e precisa agir sobre a matriz que o modelo vai de fato ver.

Uma restrição de implementação sustenta tudo isso: as etapas vivem dentro de um objeto de
pipeline que é ajustado **dentro** de cada fold de treino, nunca sobre a base inteira. Fora
disso, a média usada para padronizar, as categorias vistas pelo encoding e as componentes do
PCA carregariam informação do fold de teste, e a AUC reportada seria a de um modelo que já
viu a prova. O balanceamento acrescenta uma exigência a mais: o reamostrador só pode agir no
ajuste, nunca na predição — reamostrar o conjunto de teste mudaria a prevalência contra a
qual a métrica é calculada. Usamos o pipeline do `imbalanced-learn` exatamente porque ele é
o que respeita essa assimetria.

| etapa | o que decide | efeito medido na E2 (AUC, kNN fixo) |
|---|---|---|
| ausentes | o que fazer com o buraco: imputar pelo centro, ou imputar e marcar que havia buraco | marcar a ausência custa **−0,0016**, dentro do empate |
| encoding | como virar número uma coluna categórica: uma coluna por categoria, ou a média do alvo naquela categoria | encoding pelo alvo rende **+0,0074** |
| normalização | se e como tornar as escalas comparáveis | padronizar rende **+0,0405** — o maior efeito da grade |
| redução | reduzir a dimensão por componentes principais, ou selecionar colunas por informação mútua | PCA custa **−0,0178**; seleção custa **−0,0061** |
| balanceamento | corrigir os 25,3% de positivos sintetizando minoria ou descartando maioria | sintetizar custa **−0,0083**; descartar custa **−0,0014** |

Três leituras merecem ficar explícitas, porque voltam na §4.3.

**A escala é a etapa que decide, e é a mais barata.** Separa a melhor opção da pior por
0,0405 de AUC e custa 0,42 segundo entre a opção mais cara e a mais barata. Nenhuma outra
etapa tem essa razão entre o que entrega e o que cobra.

**Reduzir dimensão não ajudou em nenhum contexto.** Nem por componentes, nem por seleção.
Com 18 atributos de origem, a base não tem o problema que essas técnicas resolvem, e as duas
só descartam sinal. A seleção ainda é a etapa mais cara da grade, 2,60 segundos contra 0,76
sem reduzir.

**As etapas conversam entre si, e isso é o achado que justifica o desenho da ablação.** O
PCA sobre matriz não padronizada custa cerca de 0,065 de AUC; sobre matriz padronizada,
cerca de 0,002. O efeito de uma etapa não é um número só — é um número por contexto. Medir
uma etapa de cada vez devolveria a média dos dois contextos e apagaria a conversa do
relatório, e é por isso que a ablação da §4.3 é **fatorial**: quatro fatores binários, 16
células por modelo, com efeito principal e interação lidos do mesmo cubo.

Uma última ressalva, que vale para a tabela inteira acima: esses efeitos foram medidos
**com o kNN fixo**. Eles descrevem o que o pré-processamento faz para um método baseado em
distância. Não há razão para esperar que uma árvore, que decide por limiar numa coluna de
cada vez, reaja à padronização do mesmo jeito. Responder "qual técnica teve maior impacto"
com um número único sobre os oito modelos seria a resposta errada para a pergunta certa — a
§4.3 responde por modelo.
