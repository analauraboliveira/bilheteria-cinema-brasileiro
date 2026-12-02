"""Um modelo do projeto final por modulo, cada um com o mesmo contrato.

O CONTRATO, combinado na Fase 0

  pipeline()      devolve um imblearn.Pipeline novo, com o pre-processamento ja
                  escolhido e o classificador no ultimo passo, chamado "modelo".
                  Funcao e nao constante porque cada fold precisa do proprio
                  objeto: dois folds nunca podem compartilhar um transformador
                  ajustado.
  GRADE           espaco de busca, com as chaves no formato do set_params do
                  pipeline, ou seja "modelo__n_neighbors" para o classificador e
                  o nome do passo quando o que varia e a etapa inteira.
  BUSCA           como procurar: estrategia, criterio e tamanho do espaco. Quem
                  roda le daqui em vez de decidir por conta.
  JUSTIFICATIVA   uma entrada por hiperparametro, dizendo por que a faixa e
                  aquela. O enunciado pede justificativa das faixas, e ela tem
                  que morar junto da faixa, senao as duas divergem.

POR QUE O PRE-PROCESSAMENTO FICA FIXO DENTRO DE CADA MODULO
A grade de 144 combinacoes da Entrega 2 mediu o pre-processamento com o modelo
fixo. Aqui e o contrario: o modelo varia e o pre-processamento fica no que
aquela medicao escolheu. Quem mede o efeito do pre-processamento nos oito
modelos e a ablacao, que e um experimento separado, com os hiperparametros ja
ajustados. Misturar as duas coisas numa busca so faria o espaco explodir e
nenhuma das duas perguntas seria respondida.
"""
