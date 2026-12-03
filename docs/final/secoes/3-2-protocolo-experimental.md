## 3.2 Protocolo experimental

> Dona: Pessoa 1 — Ana Laura

### Problema e partição dos dados

O trabalho classifica filmes brasileiros conforme o público supera ou não o **P75 do ano anterior**. A base principal contém **2.590 filmes com alvo definido**, dos quais aproximadamente **25,3%** estão na classe positiva. A base, o alvo e os atributos são obtidos por `src/e2/base.py`, sem substituir o pré-processamento documentado na Entrega 2.

Para comparar os oito classificadores de forma consistente, adotamos **validação cruzada estratificada com dez folds externos**, embaralhamento e **semente 42**. Cada filme entra uma única vez no teste externo. Os mesmos pares treino/teste são reutilizados por todos os modelos. Essa é a partição oficial, salva em `reports/final/folds.csv`.

### Busca aninhada e prevenção de vazamento

Em cada treino externo, uma **segunda validação cruzada estratificada com cinco folds internos** seleciona os hiperparâmetros maximizando a **área sob a curva ROC (AUC)**. O fold externo não participa da busca, da escolha do modelo nem da configuração do pré-processamento.

Cada classificador é encapsulado no `imblearn.pipeline.Pipeline`. As etapas seguem a ordem **tratamento de ausentes → encoding → normalização → redução → balanceamento → modelo**. Isso evita ajustar transformadores com exemplos do teste; o balanceamento, quando escolhido, só acontece durante o ajuste no treino. O encoding pelo alvo também realiza validação cruzada interna para não usar diretamente o próprio rótulo na codificação de uma amostra de treino.

O alvo foi construído com o limiar de público observado no ano anterior. A divisão aleatória estratificada foi a escolha comum do grupo; o experimento temporal, com treino até 2017, é uma análise de robustez separada, não um fold da validação principal.

### Modelos e espaço de busca

| Modelo | Parâmetros | Valores | Estratégia |
|---|---|---|---|
| Regressão Logística | C; penalidade; pesos de classe | 0,001, 0,01, 0,1, 1, 10, 100; L1/L2; sem pesos/balanced | Grade, 24 combinações |
| Gaussian Naive Bayes | var_smoothing; quantis | 1e-12 a 1e-6 (7 valores logarítmicos); desligado/ligado | Grade, 14 combinações |
| kNN | vizinhos, pesos, distância, balanceamento | Definidos no módulo da Pessoa 2 | Conforme módulo |
| MLP | arquitetura, regularização, aprendizado, parada antecipada, balanceamento | Definidos no módulo da Pessoa 2 | Conforme módulo |
| Árvore, Bagging, Floresta, Boosting | Profundidade e demais parâmetros de cada algoritmo | Definidos nos módulos da Pessoa 3 | Conforme módulo |

Os **valores escolhidos por fold** são gravados em `reports/final/hiperparametros.csv`. O arquivo `melhores.json` registra a configuração mais frequente nas dez buscas internas, com desempate pela AUC **interna**, exclusivamente como ponte para as análises posteriores. Não escolhemos parâmetros pela avaliação externa.

### Métricas e registros

Para cada fold externo registramos **acurácia, F1, precisão, revocação, ROC AUC e precisão média (average precision)**, além dos tempos de busca, reajuste e predição. A classe positiva é o filme de sucesso. A matriz de confusão registra **VN, FP, FN e VP**; as curvas ROC armazenam os pares FPR/TPR. Cada modelo recebe média e desvio-padrão amostral calculados sobre seus dez folds externos. Um modelo incompleto **não entra** no resumo de desempenho.

Saídas previstas: `resultados.csv`, `resultados_por_fold.csv`, `matrizes_confusao.csv`, `roc_por_fold.csv`, `hiperparametros.csv`, `coeficientes_logistica.csv`, `melhores.json` e `ambiente.json`, todos na pasta `reports/final/`.

### Reprodutibilidade e ambiente

As partições usam semente 42; os módulos estabelecem sementes nos algoritmos que possuem aleatoriedade. Versões de Python, NumPy, pandas, scikit-learn e imbalanced-learn ficam registradas em `ambiente.json` quando a execução é realizada.

O comando `python src/executar_final.py --so logistica` executa um modelo, e a execução pode ser retomada sem recalcular folds já completos. Para verificar a repetição, usar um destino independente com `--destino final_repeticao --refazer` e comparar as métricas por fold da primeira e da segunda execução. **Os resultados numéricos finais só devem ser incluídos após executar e conferir as duas rodadas.**


## Execução oficial e valores finais

As duas rodadas da execução 47102957802 do GitHub Actions foram concluídas para os oito modelos. A consolidação verificou 80 avaliações externas por rodada, dez por modelo, matrizes somando 2.590 filmes por modelo e igualdade numérica dos resultados por fold, curvas ROC, matrizes, coeficientes e hiperparâmetros, excluindo tempos. Ambiente: Linux x86_64, Python 3.12.16, scikit-learn 1.9.1, NumPy 2.5.5, pandas 3.1.2 e imbalanced-learn 0.14.2.

| Modelo | Configuração representativa (moda das buscas internas) |
|---|---|
| Logística | C=0,1; L2; balanced |
| Naive Bayes | var_smoothing=1e-12; quantis desativados |
| kNN | k=41; euclidiana; pesos uniformes; sem reamostragem |
| MLP | (16,); alpha=10; taxa=0,001; sem parada antecipada; sem reamostragem |
| Árvore | profundidade=10; folha=50; gini; sem pesos |
| Bagging | peso balanced na árvore; folha=5; max_features=0,5; max_samples=0,5 |
| Floresta | balanced; max_features=sqrt; folha=10 |
| Boosting | balanced; L2=10; taxa=0,2; max_leaf_nodes=7; folha=10 |

Para os modelos desta seção, a Logística obteve AUC 0,876319 ± 0,020269, acurácia 0,837066, F1 0,684977, precisão 0,683721, revocação 0,701888 e AP 0,738031. O Naive Bayes obteve AUC 0,853405 ± 0,030596, acurácia 0,818919, F1 0,669742, precisão 0,622357, revocação 0,726364 e AP 0,679634. As matrizes somadas (VN, FP, FN, VP) são (1709, 227, 195, 459) e (1646, 290, 179, 475), respectivamente. A Logística apresenta maior AUC média; o Naive Bayes recupera mais positivos, com mais falsos positivos. A significância das diferenças depende da análise pareada da seção 4.

A suíte inicial teve 178 aprovações, uma falha de regressão do kNN e um teste de relatório ignorado. O kNN de sete vizinhos da E2 registrava AUC 0,8373897574, contra 0,8374368605 no ambiente atual. O ambiente da E2 era Windows, Python 3.12.10, scikit-learn 1.9.0, pandas 3.0.5 e NumPy 2.5.2. A diferença de ambiente é hipótese, não causa confirmada; o teste original foi preservado. A falha não ocorreu nas duas rodadas oficiais do kNN ajustado.
