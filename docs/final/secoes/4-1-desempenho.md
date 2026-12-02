# 4.1 · Desempenho dos modelos

> Dona: Ana Raquel · Orçamento: parte das páginas da §4
>
> **Estado: esqueleto.** A prosa que não depende de número está escrita. Cada lacuna é
> marcada com `«falta: … ← arquivo»` e o arquivo citado é o que a preenche. Nenhum número
> desta seção é digitado à mão: todos saem de `src/analisar_final.py`.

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

«falta: tabela de 8 modelos × 6 métricas ← `reports/final/analise/tabela_modelos.csv`»

A coluna que importa ler primeiro não é a da média, é a do desvio. Ela diz quanto o
resultado muda só por mudar a partição, e é a régua contra a qual toda diferença é julgada.

## Quem vence, e quem empata com quem vence

A regra de empate é a do enunciado e é a mesma que usamos na Entrega 2, sem reescrever:
**dois modelos empatam quando a diferença entre as médias é menor que o maior dos dois
desvios-padrão.** Ela está implementada uma vez só, em `src/e2/analise.py`, e a análise
final a importa de lá.

«falta: modelo de maior AUC média ← `tabela_modelos.csv`»
«falta: quais empatam com ele ← coluna `empata_com_o_melhor`»

A régua dos 10 folds é mais frouxa que a dos 5 folds da Entrega 2, e isso é esperado, não
defeito: o desvio típico subiu de 0,0142 para 0,0300 quando a partição passou de 5 para 10
folds, porque cada fold de teste ficou com metade dos filmes e a estimativa de cada um
ficou mais ruidosa. O efeito prático está medido — na grade de pré-processamento, o número
de combinações que empatam com o baseline subiu de 105 para 129. **Nenhuma das nove
conclusões da Entrega 2 mudou de sinal**; três mudaram de palavra, de "perde" para "empata",
com o ganho médio idêntico até a quarta casa. Isso está em
`reports/e2_10fold/comparacao_veredito.csv` e é o que autoriza a §4.3 a reaproveitar as
conclusões da E2 sem refazê-las.

## Teste estatístico

O enunciado não pede teste de hipótese; pedir empate por desvio já cumpre. Fazemos o teste
porque com oito modelos comparados sobre os mesmos folds o risco de multiplicidade é real, e
porque a pergunta "esta diferença é significativa" tem resposta estabelecida para este
desenho.

Usamos o teste de Friedman sobre os postos dos oito modelos em cada fold, seguido do
pós-teste de Nemenyi quando o Friedman rejeita. A diferença crítica do Nemenyi para oito
modelos em dez folds é **3,320** postos; o valor é calculado em `src/analisar_final.py` e
confere com a tabela publicada por Demšar.

«falta: estatística e p do Friedman ← `reports/final/analise/friedman.csv`»
«falta: pares separados pelo Nemenyi ← `reports/final/analise/nemenyi.csv`»
«falta: grupos de modelos indistinguíveis entre si ← idem»

**A ressalva que acompanha o teste.** O Friedman trata os folds como blocos independentes.
Os nossos não são: dois folds de uma validação cruzada em 10 partes compartilham cerca de
90% dos exemplos de treino. A consequência conhecida é que a variância entre folds é
subestimada e o teste é otimista — rejeita mais do que deveria. Mantemos o teste porque ele
é o padrão da área para este desenho, e registramos o limite porque ele é real. Na prática
isso significa que uma diferença que o Nemenyi declara significativa por margem estreita
deve ser lida como sugestiva, e é por isso que a regra de empate por desvio continua sendo o
critério que a §4.4 usa para falar de vencedor.

## Figuras

«falta: dispersão por fold, um ponto por modelo e fold ← `reports/figuras/final/fig-al-modelos.png`»
«falta: diagrama de diferença crítica ← `fig-al-diferenca-critica.png`»

A primeira existe para mostrar a sobreposição que a tabela de médias esconde. A segunda
mostra os grupos indistinguíveis como faixas, que é a forma honesta de apresentar o
resultado de um pós-teste com oito modelos.

## Ligação com o resto do relatório

A §4.3 toma estes vencedores e pergunta de quanto do resultado o pré-processamento é
responsável, modelo a modelo. A §4.4 explica por que o ranking tem a forma que tem, a partir
das propriedades de cada algoritmo e das características da base. A §5 da Pessoa 3 confronta
este ranking com a validação temporal — e, como a Entrega 2 mediu que o k-fold aleatório é
**0,087 otimista** em relação à partição por ano, a possibilidade de o vencedor aqui não ser
o vencedor lá é concreta e já está prevista.
