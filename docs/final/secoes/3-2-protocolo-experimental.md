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
