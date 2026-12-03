# Pessoa 1 — Protocolo, execução, Logística e Naive Bayes

## Escopo implementado

- `src/final/protocolo.py`: 10 folds externos e 5 internos, seleção pela AUC, métricas, tempos, matriz de confusão, ROC e coeficientes de regressão logística.
- `src/executar_final.py`: execução de todos os modelos registrados em `final.oficial`, modo `--so`, retomada, exportação de arquivos e ambiente.
- `src/final/modelos/logistica.py`: regularização L1/L2, faixa logarítmica de C e pesos de classe.
- `src/final/modelos/naive_bayes.py`: GaussianNB, var_smoothing e quantis opcionais.
- `tests/test_final.py`: partição, isolamento do treino, sampler, métricas, reprodutibilidade e serialização.
- `src/montar_relatorio_final.py`: combina os textos das três integrantes, sem fabricar resultados.
- `docs/final/secoes/3-2-protocolo-experimental.md`, conceitos e referências, além de notebook das seções 1–2.

## O que já existia e foi aproveitado

A Pessoa 2 já implementou `base.folds(n_splits=10, destino=...)` em `src/e2/base.py` e testes de compatibilidade para manter a Entrega 2 com cinco folds por padrão. **Não modificar o padrão de cinco folds**, pois os testes e resultados antigos dependem dele. O executável final pede explicitamente dez. O módulo `src/final/oficial.py` já fornece os leitores compartilhados. Os outros seis classificadores pertencem às Pessoas 2 e 3 e não foram alterados.

## Como executar

Na raiz do projeto, instalar as dependências de `requirements.txt` e executar:

```bash
python -m unittest discover -s tests -p test_final.py
python src/executar_final.py --so logistica
python src/executar_final.py --so naive_bayes
python src/executar_final.py --jobs 1
python src/executar_final.py --destino final_repeticao --refazer
python src/montar_relatorio_final.py
```

Cada busca aninhada pode ser demorada, especialmente para os ensembles e a MLP. O processo é retomável: os diagnósticos são gravados antes da linha que marca o fold como concluído.

## Pendências antes do fechamento do trabalho

1. Rodar a execução oficial de todos os oito modelos na base real.
2. Repetir a execução em pasta independente e comparar cada fold, sem inventar valores.
3. Conferir arquivos `reports/final/*` gerados e as figuras da Pessoa 3.
4. Depois da revisão conjunta, gerar o relatório com as seções das três integrantes.
5. Usar Pull Request para incorporar ao repositório principal da equipe.

Nenhuma coautoria adicional foi solicitada nos commits.
