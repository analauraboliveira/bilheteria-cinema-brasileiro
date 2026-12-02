# 1 · Introdução

> Dona: Laura · Orçamento: 0,75 página

**O problema.** O Brasil lançou 2.626 longas-metragens em sala entre 1995 e 2024, boa parte
deles com fomento público, do Fundo Setorial do Audiovisual ou das leis de incentivo. A
pergunta deste trabalho é se dá para saber, **antes da estreia**, quais deles vão encontrar
plateia. Formulamos como classificação: um filme é *sucesso* quando o seu público supera o
percentil 75 do público dos filmes brasileiros do ano anterior, e o modelo só pode usar o que
se sabe antes do lançamento — gênero, distribuidora, produtora, direção, UF, fomento recebido e
o histórico de público das três entidades em anos anteriores.

**O que as entregas anteriores deixaram.** A Entrega 1 mediu os atalhos que a base oferece e
que inflam qualquer resultado sem ensinar nada ao modelo: a renda, que é o próprio público
multiplicado pelo preço do ingresso, somava 0,161 de AUC; o número máximo de salas, atingido
durante a carreira, 0,108; e o alvo pela mediana global embutia o ano, com 85,6% de sucesso nos
anos 1990 contra 26,3% nos 2020. Os três saíram. A auditoria do alvo mostrou ainda que o
público forma duas populações, a de circuito limitado e a de lançamento comercial, com
fronteira perto do percentil 69, e que a mediana cai dentro da primeira; daí o corte no
percentil 75, tomado do ano anterior para já estar publicado no dia da estreia (decisão D10).
A Entrega 2 fixou o modelo, um kNN de sete vizinhos, e mediu 144 formas de preparar os dados
para ele: a normalização foi a etapa que mais pesou, e a validação temporal mostrou que um
empate em validação cruzada não garante empate prevendo o futuro.

**O que este trabalho faz.** Agora o modelo varia. Comparamos oito classificadores — kNN,
árvore de decisão, regressão logística, Naive Bayes, MLP, floresta aleatória, *bagging* e
*boosting* — sobre os mesmos 2.590 filmes com alvo, nos mesmos 10 folds estratificados, com o
hiperparâmetro de cada um escolhido por validação cruzada aninhada dentro de cada fold de
treino (decisão D11). A comparação responde a três perguntas:

1. qual modelo ordena melhor os filmes por chance de sucesso, e quais não se distinguem dele;
2. quanto do resultado vem do modelo e quanto do pré-processamento, que a Entrega 2 mediu só
   com o kNN;
3. se a resposta se sustenta fora do protocolo principal: prevendo filmes de 2018 em diante
   com treino até 2017, trocando o corte do alvo para P50 e P90, e separando ficção de
   documentário.

**Organização.** A seção 2 apresenta os conceitos dos oito modelos e das técnicas de
pré-processamento. A seção 3 descreve a base, a mudança de alvo e o protocolo experimental. A
seção 4 traz os resultados: desempenho, visualizações, efeito do pré-processamento, robustez,
interpretabilidade e custo. A seção 5 conclui, com as limitações e os trabalhos futuros.
