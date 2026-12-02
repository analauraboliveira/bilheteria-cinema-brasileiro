# 4.3 · Efeito do pré-processamento

> Dona: Ana Raquel · Orçamento: parte das páginas da §4
>
> **Estado: esqueleto.** Lacunas marcadas com `«falta: … ← arquivo»`. Os números da Entrega
> 2 citados aqui já estão medidos e não são lacuna.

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

**O que é reajustado dentro da célula.** Só o kNN e a MLP reajustam hiperparâmetro em cada
célula — o número de vizinhos num caso, o termo de regularização no outro. A razão é que o
melhor valor depende do fator: o melhor k sem padronização não é o melhor k com
padronização, porque numa escala crua a distância vira a coluna de maior amplitude e
vizinhança grande só soma ruído; congelar o k faria a falta de escala parecer pior do que é,
e o número do relatório sairia inflado. Os outros seis modelos entram com hiperparâmetro
congelado, por custo, e **isso muda a redação**: para eles o efeito medido é um limite
inferior, e a frase correta é que a técnica vale *até* X, não que vale X.

## Resultados

### Efeito principal de cada fator, por modelo

Cada efeito principal é a média das oito células com o fator ligado menos a média das oito
com ele desligado. Os dois lados têm oito células cada, por construção, e há teste que
confere esse equilíbrio — desequilíbrio aqui estragaria todos os efeitos de uma vez, sem
quebrar nada.

«falta: tabela de 4 fatores × 8 modelos ← `reports/final/analise/ablacao_efeitos.csv`»
«falta: qual fator tem o maior efeito em cada modelo ← idem»
«falta: modelos para os quais a escala é irrelevante ← idem»

### Sensibilidade: quanto cada modelo depende do pré-processamento

A amplitude entre a melhor e a pior das 16 células, por modelo. É a tradução direta da
pergunta "para quem o pré-processamento decide".

«falta: tabela de sensibilidade, modelos ordenados ← `reports/final/analise/ablacao_sensibilidade.csv`»
«falta: figura ← `reports/figuras/final/fig-al-sensibilidade.png`»

### Interações

«falta: interação PCA × escala, por modelo ← `reports/final/analise/ablacao_interacoes.csv`»
«falta: outras interações fortes ← idem»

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
