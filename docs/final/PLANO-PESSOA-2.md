# Plano da Pessoa 2 — kNN, MLP, pré-processamento e comparação estatística

> Dona: Ana Raquel · Projeto final CIN0144, Grupo 11 · escrito em 02/12/2026
>
> Base: a divisão do grupo de 01/12 e o enunciado `Projeto - CIN0144`. Este documento
> não repete a divisão; ele a organiza em ordem de execução, separa o obrigatório do
> que levanta a nota, e diz de onde sai cada número do texto.

---

## 1 · A pergunta que amarra a minha parte

Tudo que me cabe responde a **uma** pergunta:

> **O que decide o acerto neste problema: a escolha do modelo ou a escolha do
> pré-processamento?**

A Entrega 2 já respondeu metade disso. Com o **modelo fixo** (kNN, k = 7), trocar o
pré-processamento moveu a AUC em **0,122** — de 0,731 a 0,853. Falta a outra metade:
com o **pré-processamento fixo**, quanto move trocar o modelo? E o efeito do
pré-processamento é o mesmo nos oito modelos, ou só nos que medem distância?

Essa pergunta é a espinha das minhas quatro entregas, e é por isso que elas não são
quatro tarefas soltas:

| entrega | o que ela responde |
|---|---|
| `knn.py` + `mlp.py` | dois dos oito competidores, agora com hiperparâmetro ajustado |
| `analisar_final.py` | **qual modelo vence**, e se a diferença se sustenta estatisticamente |
| grade das 144 em 10 folds | **as conclusões da E2 sobreviveram** ao protocolo novo? |
| `ablacao.py` | **o efeito do pré-processamento é o mesmo nos oito modelos?** |

E as três seções do relatório são exatamente essas respostas em prosa:
§4.1 = qual modelo vence · §4.3 = qual pré-processamento pesou ·
§4.4 = por que, dadas as propriedades de cada algoritmo e dos dados.

**A frase que eu quero ter no fim** (e que ainda não sei se é verdadeira — é hipótese a
medir, não conclusão a provar):

> A normalização, que move a AUC do kNN em até 0,041 e nunca perdeu em 108 contextos, é
> irrelevante para árvores e ensembles, que particionam por limiar e não por distância.
> Logo, "qual pré-processamento usar" não é uma pergunta do projeto — é uma pergunta do
> modelo escolhido.

Se a medição desmentir, a frase muda; o que não muda é que a §4.4 tem que explicar o
**mecanismo**, não exibir a tabela.

---

## 2 · Dependências: o que me trava e o que eu travo

```
  Pessoa 1 ──── protocolo.py, resultados_por_fold.csv, hiperparametros.csv ───┐
                                                                              ▼
                                                           [ MINHA PARTE ]
                                                                   │
                 melhor pipeline de cada modelo ───────────────────┤──► Pessoa 3 (robustez)
                 §4.1 e §4.4 ──────────────────────────────────────┘    Pessoa 3 (Conclusões)
```

**Não dependem de ninguém** (posso começar hoje, antes do Marco 1):

1. `--folds` em `executar_e2.py` e a grade das 144 em 10 folds — usa só código da E2.
2. `knn.py` e `mlp.py` como módulos com `pipeline()`, `GRADE`, `BUSCA` e
   `JUSTIFICATIVA`, testados sozinhos com `GridSearchCV`/`RandomizedSearchCV`.

**Dependem do Marco 1** (protocolo da Pessoa 1 na `main`): rodar os meus dois modelos
pelo `executar_final.py`.

**Dependem do Marco 2** (resultados oficiais congelados): `analisar_final.py`,
`ablacao.py`, a tabela de custo, e as três seções.

**Eu travo a Pessoa 3 duas vezes.** A §5 (Conclusões) dela só fecha depois da minha §4.1
e §4.4, e a robustez dela precisa do melhor pipeline de cada modelo. Então a ordem
interna da minha Fase 3 é: **primeiro o melhor pipeline de cada modelo** (arquivo curto,
sai em minutos a partir de `hiperparametros.csv` + `resultados.csv`), **depois** o resto.
Não deixar a Laura esperando por causa da minha ablação.

---

## 3 · Ordem de execução, com o critério de pronto de cada passo

### Fase 1 — antes do protocolo (não bloqueada)

**P1. `--folds` em `executar_e2.py` + grade das 144 em 10 folds → `reports/e2_10fold/`**

- Mudança mínima: `base.folds(n_splits=10)` e `--folds N` no `argparse`, com o destino
  virando `reports/e2_<N>fold/` quando `N != 5`. A rodada oficial de 5 folds **não pode
  ser sobrescrita** — ela é o que o relatório da E2 entregue reporta.
- Custo: a rodada de 5 folds levou o que está em `reports/e2/resultados.csv`
  (`tempo_total_s`); 10 folds ≈ 2×. Rodar em segundo plano.
- **Pronto quando:** `reports/e2_10fold/resultados.csv` tem 144 linhas sem erro, e eu
  tenho uma tabela de três colunas (conclusão da E2 · se manteve em 10 folds · ganho
  novo) para as cinco afirmações da §5.2 da E2.
- **Atenção:** se uma conclusão cair, isso é **resultado**, não defeito. Entra no texto
  como "a conclusão X da E2 não sobrevive a 10 folds, porque …".

> **Correção, medida em 02/12.** Eu tinha escrito aqui que o desvio entre folds *cai*
> com mais folds e que a regra de empate ficaria mais exigente. **É o contrário**, e
> medimos: o desvio típico passou de **0,0142** em 5 folds para **0,0300** em 10. O
> número de folds não reduz o ruído de cada fold — ele reduz o tamanho de cada fold de
> teste, de 518 filmes para 259, e uma AUC estimada em metade dos filmes é mais
> ruidosa. A regra de empate (diferença < maior desvio) usa esse desvio como régua, então
> ela **afrouxa**: as combinações que empatam com o baseline sobem de 105 para 129, e o
> baseline sai da 8ª posição para a 1ª. Consequência prática: comparar *vereditos* entre
> 5 e 10 folds confunde o tamanho do efeito com o tamanho da régua. Por isso o
> `comparar_folds.py` reporta também o **ganho médio pareado**, que não depende da regra,
> e separa "o efeito mudou" de "só a régua afrouxou".

> **Resultado das três rodadas, fechado em 02/12.** `oficial` (5 folds, ambiente da E2),
> `controle` (5 folds, esta máquina) e `final` (10 folds, esta máquina).
> **Nenhuma das 9 conclusões da E2 mudou com o efeito junto.** Cinco se mantêm
> literalmente; três trocam de veredito só porque a régua afrouxou — `mediana_indicadora`,
> `subamostragem` e `kbest` saem de "perde" para "empata" com o ganho praticamente
> idêntico. Os ganhos médios pareados entre controle e final: padronização +0,0405 →
> +0,0394, encoding pelo alvo +0,0075 → +0,0075, PCA −0,0178 → −0,0181, kbest −0,0062 →
> −0,0068. O ambiente mexeu **uma vez**: o encoding pelo alvo cai de "vence" para
> "empata" entre `oficial` e `controle` porque uma das 72 comparações pareadas virou
> derrota, com ganho igual (+0,0074 contra +0,0075). Fica registrado em vez de
> arredondado — é o tipo de instabilidade que a banca pode perguntar. Nada do relatório
> da E2 precisa ser retratado.

**P2. `src/final/modelos/knn.py`**

| hiperparâmetro | faixa | justificativa |
|---|---|---|
| `n_neighbors` | ímpares de 1 a 51 | ímpar evita empate na votação binária; 51 ≈ √2 331 (treino de cada fold), o limite superior usual |
| `weights` | `uniform`, `distance` | com 25,3% de positivos, peso por distância é a defesa contra vizinhança desbalanceada |
| `metric` | `manhattan`, `euclidean` | em dimensão alta a L1 degrada menos (Aggarwal 2001); a matriz tem ~18 colunas com encoding pelo alvo, ~76 com one-hot |

Pré-processamento fixo: o vencedor da E2 — **encoding pelo alvo + padronização**, sem
redução, balanceamento a decidir entre `sem` e `subamostragem` (o SMOTE perdeu 6 vezes e
venceu 1 na E2; não vale o custo). Grade: 26 × 2 × 2 × 2 = **208 pontos**, viável em grid
exaustivo.

**P3. `src/final/modelos/mlp.py`**

| hiperparâmetro | faixa | justificativa |
|---|---|---|
| `hidden_layer_sizes` | `(32,)`, `(64,)`, `(128,)`, `(64,32)`, `(128,64)` | uma camada é o suficiente para fronteira não linear nesta dimensão; duas entram para medir se a profundidade paga |
| `alpha` | log de 1e-5 a 1e-1 | a regularização é o que controla sobreajuste com 2 331 filmes de treino |
| `learning_rate_init` | 1e-3, 1e-2 | adam é robusto a isto, mas 1e-2 muda a convergência com `early_stopping` |
| `early_stopping` | `True` | 10% do treino como validação interna; sem isso o custo da busca aninhada explode |

**Busca aleatória, `n_iter = 20`**, não exaustiva — ver o risco R2 abaixo.
Padronização é **obrigatória** aqui (gradiente em escalas mistas não converge); isso é
decisão, não opção, e vai escrito na `JUSTIFICATIVA`.

### Fase 3 — depois do Marco 2

**P4. Melhor pipeline de cada modelo** → entrega à Pessoa 3. Arquivo curto, sai primeiro.

**P5. `src/analisar_final.py`**
- Tabela média ± desvio de AUC, F1, acurácia, precisão, revocação, precisão média.
- Regra de empate reaproveitada de `src/e2/analise.py` (`empata()`), sem reescrever.
- **Friedman** sobre `resultados_por_fold.csv`: 8 modelos × 10 folds, blocos = folds.
- **Pós-teste de Nemenyi** com diagrama de distância crítica (Demšar 2006).
- Figuras `fig-al-modelos`, `fig-al-diferenca-critica`, `fig-al-sensibilidade`, `fig-al-custo`.

> **Escrito em 02/12, antes do Marco 2.** O arquivo existe e tem 21 testes verdes sobre
> tabela sintética. Ele consome `reports/final/resultados_folds.csv`, uma linha por modelo
> e fold — esse é o contrato que a Pessoa 1 precisa cumprir, e está declarado no topo do
> módulo. A diferença crítica é conferida contra a tabela publicada de Demšar: para k=8 e
> 10 folds, 3,320. Média e desvio da tabela são derivados dos mesmos folds que alimentam o
> teste, em vez de lidos de um resumo, para que as duas leituras nunca discordem.

**P6. Tabela de custo computacional** — tempo de busca, de ajuste e de predição por
modelo, de `resultados.csv` da Pessoa 1. Tratar como **resultado**, não apêndice: se o
MLP custa 40× o Naive Bayes para empatar com ele, isso entra na conclusão.

**P7. `src/final/ablacao.py`** — 4 fatores binários × 8 modelos = **16 células por
modelo**, 128 pipelines × 10 folds. Fatorial completo, porque a E2 **já provou que há
interação** (PCA × normalização: −0,065 sem escala, −0,002 com escala).

> **Escrito em 02/12, antes do Marco 2.** 25 testes verdes. Dois pontos que o relatório
> tem de citar. Primeiro: o fator "seleção" entra como **PCA**, e não como a melhor das
> duas opções, justamente porque é no PCA que mora a interação medida na E2 — a pergunta
> é se ela reaparece nos outros sete modelos ou se era um fato sobre o kNN. Segundo: a
> célula de referência é o baseline da E2 (one-hot, sem escala, sem redução, sem
> balanceamento), então todo ganho da tabela é contra "imputar e mais nada".
>
> O re-ajuste do R1 ficou parcial, e isso vai escrito. Os meus dois modelos reajustam
> dentro de cada célula, numa grade reduzida ao hiperparâmetro que conversa com os
> fatores: no kNN o `k`, porque o melhor `k` sem padronização não é o melhor com; na MLP
> o `alpha`, porque PCA muda quantos pesos existem para penalizar. Os seis modelos das
> outras duas pessoas saem congelados, por custo. Consequência na redação: para esses
> seis, "a técnica vale **até** X", não "vale X".
>
> Há um teste que planta a interação da E2 na tabela sintética e exige que a conta a
> encontre. Se ele cair, o desenho fatorial não está pagando o que custa a mais.

### Fase 4 — as seções

§4.1 → §4.3 → §4.4, nessa ordem, porque a §4.4 cita as duas primeiras.

---

## 4 · Os riscos reais, e o que eu faço com cada um

**R1 · O confundimento da ablação.** A divisão diz "com os hiperparâmetros já
ajustados". Mas os hiperparâmetros foram escolhidos **sob um pré-processamento**: o k
ótimo do kNN com padronização não é o k ótimo sem padronização. Rodar a ablação com o k
congelado mede *"este pipeline com este k"*, não *"o efeito da escala"* — e **superestima**
o efeito, porque a célula sem escala roda com um k sintonizado para o espaço escalado.

→ **Decisão:** rodar sem re-ajuste nos oito modelos (barato, comparável), **e** re-ajustar
dentro das células do kNN e do MLP (os dois sensíveis a escala, onde o viés é maior). A
diferença entre as duas leituras vira uma frase da §4.3 e é exatamente o tipo de ressalva
que separa um trabalho correto de um trabalho cuidadoso. Se o custo do re-ajuste do MLP
inviabilizar, faço só no kNN e **declaro a limitação por escrito** — limitação declarada
não tira nota; limitação escondida tira.

**R2 · O custo do MLP na validação aninhada.** 10 folds externos × 5 internos = 50
ajustes por ponto da grade. Grade exaustiva de 5 × 5 × 2 = 50 pontos daria **2 500
ajustes de MLP**. Com `RandomizedSearchCV(n_iter=20)` cai para 1 000, e `early_stopping`
corta cada ajuste. Fixar `max_iter=300` e **contar as não-convergências em vez de
silenciar o aviso**: MLP que não converge é resultado, e entra na §4.4 como custo.

**R3 · Friedman com folds que não são independentes.** Os 10 folds compartilham ~90% do
treino entre si. O teste assume blocos independentes e, nessas condições, é conhecidamente
otimista (Dietterich 1998). → Reporto o p como **indicativo**, mantenho a regra de empate
do grupo (diferença < maior desvio) como critério forte, e digo isso em uma frase. É a
diferença entre citar um teste e entender o que ele assume.

**R4 · A grade de 10 folds pode desmentir a E2.** Previsto no item P1 acima: vira texto,
não vira problema.

**R5 · Vazamento no encoding pelo alvo.** Já fechado: `src/e2/etapas/encoding.py` usa
`TargetEncoder(cv=5, shuffle=True)`, com cross-fitting interno — nenhum filme de treino é
codificado com o próprio rótulo. Só preciso **garantir que ele continue dentro do
`Pipeline`** nos módulos novos, nunca aplicado antes dos folds.

**R6 · kNN com k = 51 e subamostragem.** A subamostragem reduz o treino a ~2 × 590 = 1 180
filmes. k = 51 sobre 1 180 ainda é válido, mas a faixa efetiva encolhe; conferir que
nenhum ponto da grade pede mais vizinhos do que a classe minoritária tem.

---

## 5 · A separação entre a base e o texto

Regra do grupo, que eu quero cumprir à risca: **nenhum número do relatório é digitado à
mão**. Cada afirmação aponta para o arquivo que a produz.

| seção | afirmação | arquivo que a sustenta |
|---|---|---|
| §4.1 | tabela de 8 modelos × 6 métricas, média ± desvio | `reports/final/analise/tabela_modelos.csv` |
| §4.1 | quem empata com o melhor | idem, coluna `empata_com_o_melhor` |
| §4.1 | p do Friedman e pares do Nemenyi | `reports/final/analise/friedman.csv`, `nemenyi.csv` |
| §4.1 | figura de ranking e dispersão por fold | `reports/figuras/final/fig-al-*.png` |
| §4.3 | efeito de cada fator por modelo | `reports/final/analise/ablacao.csv` |
| §4.3 | conclusões da E2 que sobrevivem a 10 folds | `reports/e2_10fold/resultados.csv` |
| §4.4 | custo por modelo | `reports/final/analise/custo_modelos.csv` |
| §4.4 | relação desempenho × propriedade do algoritmo | prosa, apoiada nas três tabelas acima |

**Estrutura de arquivos** (seguindo a convenção da E2, uma seção por arquivo com a linha
`> Dona:`):

```
docs/final/secoes/4-1-desempenho.md
docs/final/secoes/4-3-efeito-do-preprocessamento.md
docs/final/secoes/4-4-analise-dos-resultados.md
docs/final/secoes/conceitos-knn-mlp-preprocessamento.md
reports/final/analise/          ← só minha, sem conflito com as outras
reports/figuras/final/fig-al-*  ← meu prefixo
src/final/modelos/{knn,mlp}.py
src/final/ablacao.py
src/analisar_final.py
```

A formatação final (DOCX/PDF) fica por último e não é minha; eu entrego Markdown com as
tabelas geradas.

---

## 6 · O que é obrigatório e o que leva de 9 a 10

A Entrega 2 tirou 9. Não tenho o retorno escrito da professora no repositório, então o
que segue é leitura do enunciado, não do feedback — **conferir com a Jusciomara ou com o
retorno da E2 antes de investir nas linhas da direita.**

### Obrigatório — sem isto, perde ponto

| # | exigência do enunciado | onde eu entrego |
|---|---|---|
| O1 | kNN e MLP avaliados, entre os 8 algoritmos | `knn.py`, `mlp.py` |
| O2 | faixas e valores finais de hiperparâmetros **justificados** | `GRADE` + `JUSTIFICATIVA` nos dois módulos, tabela na §3 da Pessoa 1 |
| O3 | 10 folds, sem vazamento, pipelines | protocolo da Pessoa 1; eu só não posso quebrá-lo |
| O4 | tabelas com média e desvio de AUC, F1, acurácia | §4.1 |
| O5 | "quais técnicas de pré-processamento tiveram maior impacto" | §4.3 |
| O6 | "comparar o desempenho, relacionando propriedades do algoritmo às características do problema" | §4.4 |
| O7 | custo computacional discutido | tabela de custo + §4.4 |

### O que levanta a nota

| # | o que faço a mais | por que vale ponto |
|---|---|---|
| N1 | **ablação por modelo, não global** | o enunciado pede "maior impacto"; a resposta honesta é *"depende do modelo"*. Mostrar que a escala decide para kNN/MLP e é irrelevante para árvore responde a pergunta melhor do que uma média sobre os oito |
| N2 | **teste estatístico com pós-teste** | o enunciado não pede Friedman. Pedir empate por desvio já cumpre; Friedman + Nemenyi mostra que sabemos o que é diferença significativa com múltiplas comparações |
| N3 | **declarar o confundimento do R1** | reconhecer o limite de uma medição própria é o sinal mais barato e mais raro de maturidade |
| N4 | **a ressalva do R3** (folds dependentes) | citar o teste é comum; saber o que ele assume, não |
| N5 | **amarrar à robustez temporal da Pessoa 3** | a E2 já mostrou que o baseline cai de 0,827 para 0,588 fora do tempo. Se o modelo que vence em 10 folds não for o que vence no teste temporal, essa é **a conclusão mais interessante do trabalho** — e é minha §4.4 que tem que dizê-la |
| N6 | **continuidade com a E2** | somos o único grupo que pode dizer "testamos esta conclusão duas vezes, com 5 e com 10 folds". Usar isso |
| N7 | **custo como critério, não apêndice** | o enunciado lista custo no mesmo nível de desempenho e interpretabilidade. Tratar como terceiro eixo da recomendação final, não como curiosidade |

### O que **não** fazer

- Não ampliar a grade só para parecer completa: grade grande sem justificativa é ruído,
  e o enunciado pede **justificativa das faixas**.
- Não reescrever o que já existe. `analise.empata()`, `analise.figuras()` e
  `espaco.construir_pipeline()` são reaproveitados.
- Não corrigir o trabalho das outras (regra do grupo). Divergência vai para o grupo.
- Não tocar em `base.py` e `executar_e2.py` depois da Fase 1 — uma mudança de parâmetro,
  e só.

---

## 7 · O meu teste de qualidade

Os testes do protocolo (`tests/test_final.py`) são da Pessoa 1. Estes são **os meus
gates** — rodo antes de cada PR, e rodo de novo antes de dizer que a parte está pronta.

**Nos módulos de modelo**

1. `knn.py`: todo `n_neighbors` da grade é ímpar, e nenhum excede o tamanho da classe
   minoritária no menor fold de treino (crítico com subamostragem — R6).
2. `mlp.py`: a padronização está no pipeline; `pipeline()` sem escala deve **falhar o
   teste**, não rodar devagar.
3. Os dois: `pipeline()` devolve um `imblearn.Pipeline` cujo último passo é o
   classificador, e o sampler (se houver) não vê o fold de teste.

**Na ablação**

4. Cada uma das 16 células **de fato muda o pipeline**: comparar a representação dos
   passos par a par e falhar se duas células forem idênticas. (É o erro que passa
   despercebido: a célula "sem escala" continuar com o `StandardScaler`.)
5. O número de linhas de `ablacao.csv` é exatamente 8 × 16 × 10 folds.

**Na análise**

6. O Friedman só entra com modelos presentes nos **10** folds; se algum modelo falhou em
   um fold, ele sai do teste e isso vai escrito.
7. A ordem dos folds é a mesma para todos os modelos — conferir contra `folds.csv`, não
   assumir.
8. **Recálculo à mão:** escolher uma linha da §4.1 e recomputá-la de
   `resultados_por_fold.csv` com uma expressão de uma linha, fora do
   `analisar_final.py`. Se não bater, o defeito é meu.

**Determinismo**

9. Rodar `ablacao.py` e `analisar_final.py` **duas vezes** e comparar os CSV byte a byte.
   Diferença = semente solta em algum lugar.

**Coesão do texto** (o "respostas coesas" do pedido)

10. Cada afirmação numérica das minhas três seções aponta para uma linha da tabela da §5
    deste plano. Varredura final: nenhum número no texto sem arquivo de origem.
11. §4.1, §4.3 e §4.4 respondem, nessa ordem, às três perguntas da §1 deste plano — e a
    §4.4 **não** repete tabela, ela explica mecanismo.
12. Leio as três seções em voz alta na ordem do relatório. Se a §4.4 puder ser lida sem a
    §4.3, ela não está amarrada.

---

## 8 · Apresentação: 10 min + 5 min de perguntas

O grupo tem 10 minutos para o projeto inteiro, e cada uma apresenta o que fez — então eu
tenho ~3 minutos. Três minutos cabem **uma** ideia, não quatro.

A minha ideia: **"o pré-processamento vale mais que o modelo — mas só para os modelos que
medem distância."**

Para as perguntas, o HTML de conceitos que acompanha este plano
(`docs/final/conceitos-pessoa-2.html`) cobre o projeto inteiro, não só a minha parte,
porque pergunta de banca não respeita a divisão de trabalho.

---

## 9 · Checklist de execução

- [x] P1 · `--folds` em `executar_e2.py`, grade das 144 em 10 folds
- [x] P1b · tabela "conclusão da E2 × sobreviveu a 10 folds" — nenhuma caiu
- [x] P2 · `src/final/modelos/knn.py` com `GRADE`, `BUSCA`, `JUSTIFICATIVA`
- [x] P3 · `src/final/modelos/mlp.py` idem
- [ ] Marco 1 · rodar os dois pelo `executar_final.py` da Pessoa 1
- [ ] P4 · melhor pipeline de cada modelo → **entregar à Pessoa 3 primeiro**
- [~] P5 · `src/analisar_final.py` — escrito e testado; falta rodar com dado real
- [~] P6 · `src/final/custo.py` — escrito e testado; falta rodar com dado real
- [~] P7 · `src/final/ablacao.py` — escrito e testado; re-ajuste só nos meus dois
- [ ] Gates 1–9 verdes
- [~] §4.1 · desempenho dos modelos — esqueleto escrito, 8 lacunas
- [~] §4.3 · efeito do pré-processamento — esqueleto escrito, 7 lacunas
- [~] §4.4 · análise dos resultados — esqueleto escrito, 7 lacunas
- [x] Conceitos: kNN, MLP, pré-processamento — **fechada, sem lacuna**
- [x] Notebook final, seções 3–4 — `notebooks/Final_secoes_3_4_Ana_Raquel.ipynb`
- [ ] Gates 10–12 (coesão do texto)
- [x] Referências próprias listadas — `docs/final/referencias-pessoa-2.md`

### Escrito em 02/12, antes do Marco 2

As três seções da §4 saíram em esqueleto: toda a prosa que não depende de número está
escrita, e cada buraco é uma lacuna marcada `«falta: o que ← arquivo que preenche»`.
`tests/test_p2_secoes.py` guarda a convenção — lacuna sem fonte é vermelho, e a linha
"Estado: esqueleto" tem que cair junto com a última lacuna. O gate `nenhuma_lacuna_sobrou`
fica pulado enquanto a execução oficial não rodar e vermelho se alguém fechar o relatório
com buraco.

A seção de Conceitos é a única das quatro que não depende do Marco 2, e por isso está
fechada. Os números que ela cita são todos da Entrega 2, já medidos.

O custo (P6) mede ajuste e predição **separados**, porque kNN e MLP têm perfis opostos e
a média esconderia o único fato que importa ali: em qual das duas pontas cada modelo paga.
A coluna que a §4.4 lê é `fracao_no_ajuste`.
