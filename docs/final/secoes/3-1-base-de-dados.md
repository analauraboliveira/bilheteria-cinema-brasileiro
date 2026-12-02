# 3.1 · Base de dados: EDA resumida e mudança de alvo

> Dona: Laura · Orçamento: 0,75 página
>
> Os números vêm de `reports/e2/base_descricao.json`, `reports/e2/base_ausencia.csv`,
> `reports/e2/base_ausencia_estrutural.csv` e das tabelas `reports/alvo_*.csv` da auditoria do
> alvo. A base e os atributos são os da Entrega 2, sem alteração.

**Origem.** A listagem oficial da ANCINE de filmes brasileiros lançados entre 1995 e 2024 é a
base primária, uma linha por filme. Ela é unida pelo número do CPB aos registros de fomento
direto (FSA) e indireto (leis de incentivo) da própria ANCINE; o IPCA do Banco Central deflaciona
a renda e a população do IBGE dá contexto de mercado. São 2.626 filmes e 35 colunas, todas de
fontes abertas, sem cadastro nem chave de API, com o bruto versionado no repositório.

**O que a exploração mostrou.** O público tem cauda muito longa: mediana de 2.806 espectadores
e média de 148.399, assimetria 10,0 e curtose 135,2. O 1% de maior público concentra 36% do
total e a metade de menor público fica com 0,28%. A cauda não é *outlier* a remover: ela é o
fenômeno que queremos prever. No logaritmo do público, uma mistura de duas gaussianas separa
os filmes de circuito limitado dos lançamentos comerciais na altura do percentil 68,7 (figura
12 da Entrega 1). O número de lançamentos cresceu catorze vezes
entre 1995 e 2024 e o público mediano por filme caiu quinze vezes, boa parte por documentários
de circuito limitado.

**A mudança de alvo.** O enunciado sugere sucesso como público acima da mediana. Com a mediana
global, 85,6% dos filmes dos anos 1990 são sucesso e só 26,3% dos anos 2020: o modelo aprende o
calendário. A mediana do próprio ano resolve isso, mas só se conhece depois de todas as estreias
do ano, e separa filmes pequenos de filmes pequenos. O alvo adotado é o **percentil 75 do público
dos filmes brasileiros do ano anterior** (D10): perto da fronteira entre as duas populações e já
publicado no dia da estreia. Ficam **2.590 filmes** com alvo — saem 22 sem público informado e
14 de 1995, que não têm ano anterior — e **25,3%** deles são sucesso. A proporção fica entre
23,0% e 29,1% nas quatro décadas, porque o limiar acompanha o ano; dentro da década de 2020 ela
oscila de 10,2% em 2020 a 34,9% em 2021, efeito de um limiar que vem de um ano de mercado muito
diferente.

**Os 18 atributos.** Doze numéricos — o ano, as contagens de filmes anteriores da direção, da
distribuidora e da produtora, coprodução, os indicadores e as contagens de fomento, e três
históricos de sucesso —, quatro nominais (gênero, UF, distribuidora e origem do fomento) e dois
ordinais (experiência da direção e porte da distribuidora). Os históricos são o logaritmo da
mediana do público dos filmes da mesma entidade em anos estritamente anteriores; um teste no
código multiplica por mil o público de um ano e confere que nenhum histórico daquele ano ou de
antes muda. Renda, salas e qualquer coluna conhecida só depois da estreia ficam fora, e a
montagem do X interrompe a execução se uma delas aparecer.

**Ausentes.** Fora dos históricos, a maior ausência é de 0,46%, nas colunas de fomento. Nos
históricos ela é alta — 67,9% na direção, 59,6% na produtora e 20,8% na distribuidora — e
**estrutural**: em mais de 99,8% dos casos a entidade nunca tinha lançado filme antes. Não é
dado perdido, é estreia, e o tratamento precisa deixar o modelo ver isso (§2, tratamento de
ausentes).

**Cardinalidade.** Distribuidora tem 455 categorias, 278 delas com um único filme, e direção
tem 1.738; por isso as identidades entram pelos históricos e pelas contagens, e não como
categorias. As nominais restantes passam por *one-hot* com agrupamento das raras ou por
*encoding* pelo alvo, conforme o modelo.
