# Trabalho 1 — Otimização Aplicada à Análise de Dados
## Problema da Mochila 0-1 (Knapsack Problem) — Proposta 1

**Autores:** Matheus Nantes Mendes de Oliveira e Alberani Gertrudes Filho  
**Matrícula:** 22408284 e 22401983 | **Turma:** A/B — CEUB | **Data:** 25/05/2026

---

## Como rodar

### Google Colab (recomendado)
1. Abra o arquivo `T1_Otimizacao_Proposta1.ipynb` no [Google Colab](https://colab.research.google.com)
2. Execute **Ambiente de execução → Reiniciar e executar tudo**
3. A célula de instalação cuida de tudo automaticamente

### Windows local
```bash
pip install pyomo highspy matplotlib numpy pandas
```
Depois abra o `.ipynb` no Jupyter ou rode:
```bash
python T1_Otimizacao_Proposta1.py
```

---

## Arquivos

| Arquivo | Descrição |
|---------|-----------|
| `T1_Otimizacao_Proposta1.ipynb` | Notebook principal com todo o código |
| `T1_Otimizacao_Proposta1.pdf` | Relatório em PDF |
| `grafico1_itens.png` | Itens escolhidos vs. não escolhidos |
| `grafico2_comparacao.png` | Ótimo ILP × Heurística Gulosa |
| `grafico3_sensibilidade.png` | Análise de sensibilidade |

---

## Sobre o problema

Implementação do **Problema da Mochila 0-1** usando Pyomo com solver HiGHS.  
Seed: `42` | n = 30 itens | W = 112 kg | Utilidade ótima: **1020 pts** | Gap gulosa: **0,69%**
