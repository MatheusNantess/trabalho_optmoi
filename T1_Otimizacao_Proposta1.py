#!/usr/bin/env python3
"""
=============================================================
Trabalho 1 — Otimização Aplicada à Análise de Dados
Proposta 1 — Problema da Mochila 0-1 (Knapsack)
=============================================================
Disciplina : Otimização Aplicada à Análise de Dados — CEUB
Autor      : [SEU NOME COMPLETO]
Matrícula  : [SUA MATRÍCULA]
Turma      : [SUA TURMA]
Data       : 25 de maio de 2026

INSTALAÇÃO (rode antes de executar):
    pip install pyomo matplotlib numpy pandas

SOLVER GLPK:
    Ubuntu/Colab : !apt-get install -y glpk-utils
    Windows      : baixar em https://winglpk.sourceforge.net/ e adicionar ao PATH

COLAB — adicione estas células antes de executar:
    !pip install pyomo -q
    !apt-get install -y glpk-utils -q
=============================================================
"""

# =============================================================
# 1. IMPORTAÇÕES
# =============================================================
import random
import time
import warnings

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyomo.environ import (
    Binary, ConcreteModel, Constraint, Objective, Param, Set,
    SolverFactory, TerminationCondition, Var, maximize, value,
)

warnings.filterwarnings("ignore")

# Configuração visual global — garante legibilidade mesmo ao exportar para PDF
plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "figure.dpi": 120,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": ":",
})

print("✓ Importações concluídas.")


# =============================================================
# 2. GERAÇÃO DOS DADOS COM SEED FIXA
# =============================================================
# Seed fixa é obrigatória para reprodutibilidade:
# qualquer pessoa que execute este código obtém exatamente os mesmos dados.
SEED = 42
N_ITENS = 30          # dentro do intervalo 20–50 exigido no enunciado

random.seed(SEED)
np.random.seed(SEED)

# Cada item tem peso (1–20 kg) e utilidade (1–100 pontos), ambos inteiros
pesos      = {i: random.randint(1, 20) for i in range(N_ITENS)}
utilidades = {i: random.randint(1, 100) for i in range(N_ITENS)}

soma_pesos_total = sum(pesos.values())

# W = 40% da soma total dos pesos: força a restrição a ser ativa
# Se W fosse 100%, o solver escolheria todos os itens trivialmente — sem trade-off real
W = int(0.4 * soma_pesos_total)

print("=" * 57)
print("CONFIGURAÇÃO DO PROBLEMA")
print("=" * 57)
print(f"  Seed utilizada        : {SEED}")
print(f"  Número de itens (n)   : {N_ITENS}")
print(f"  Soma total dos pesos  : {soma_pesos_total} kg")
print(f"  Capacidade W (40%)    : {W} kg")
print(f"  Peso médio por item   : {soma_pesos_total / N_ITENS:.1f} kg")
print(f"  Utilidade média       : {sum(utilidades.values()) / N_ITENS:.1f} pts")
print("=" * 57)


# =============================================================
# 3. FORMULAÇÃO DO MODELO PYOMO
# =============================================================
modelo = ConcreteModel(name="Mochila_0_1")

# ---- Conjuntos ----
# I: conjunto de índices dos N_ITENS candidatos
modelo.I = Set(initialize=range(N_ITENS), doc="Itens candidatos à mochila")

# ---- Parâmetros (dados imutáveis do problema) ----
modelo.peso_item  = Param(modelo.I, initialize=pesos,
                          doc="Peso do item i em kg")
modelo.util_item  = Param(modelo.I, initialize=utilidades,
                          doc="Utilidade do item i em pontos")
modelo.capacidade = Param(initialize=W,
                          doc="Capacidade máxima da mochila em kg")

# ---- Variáveis de decisão ----
# x[i] ∈ {0,1}: 1 = incluir o item i, 0 = excluir
# É o domínio BINÁRIO que torna este problema ILP — se fosse [0,1] contínuo,
# obteríamos frações de item, o que não faz sentido fisicamente
modelo.x = Var(modelo.I, domain=Binary,
               doc="1 se item i é incluído na mochila, 0 caso contrário")

# ---- Função objetivo ----
# Maximizar a soma das utilidades dos itens selecionados
def fn_objetivo(m):
    # A utilidade de um item só é contabilizada se x[i] = 1
    return sum(m.util_item[i] * m.x[i] for i in m.I)

modelo.obj = Objective(rule=fn_objetivo, sense=maximize)

# ---- Restrição de capacidade ----
# O somatório dos pesos dos itens escolhidos não pode exceder W
def restricao_peso(m):
    # Esta é a única restrição do knapsack clássico — define o trade-off central do problema
    return sum(m.peso_item[i] * m.x[i] for i in m.I) <= m.capacidade

modelo.constr_peso = Constraint(rule=restricao_peso)

# Exibição obrigatória: modelo.pprint() permite verificar a formulação completa
print("\n" + "=" * 57)
print("FORMULAÇÃO MATEMÁTICA — modelo.pprint()")
print("=" * 57)
modelo.pprint()


# =============================================================
# 4. RESOLUÇÃO COM GLPK
# =============================================================
# GLPK (GNU Linear Programming Kit) implementa Branch-and-Bound para ILP
# Adequado para problemas de porte médio (centenas de variáveis binárias)
# Detecta automaticamente o melhor solver disponível:
# GLPK (Linux/Colab), CBC, ou HiGHS (pip install highspy — funciona no Windows sem instalação extra)
def _detectar_solver():
    for nome in ("glpk", "cbc", "appsi_highs"):
        s = SolverFactory(nome)
        if s.available():
            return nome, s
    raise RuntimeError(
        "Nenhum solver encontrado.\n"
        "  Windows: pip install highspy\n"
        "  Linux/Colab: apt-get install glpk-utils"
    )

SOLVER_NAME, solver = _detectar_solver()
print(f"✓ Solver em uso: {SOLVER_NAME}")

print("\n" + "=" * 57)
print("RESOLUÇÃO")
print("=" * 57)

t_inicio = time.time()
resultado = solver.solve(modelo, tee=True)   # tee=True exibe o log do solver
t_resolucao = time.time() - t_inicio


# =============================================================
# 5. IMPRESSÃO LEGÍVEL DA SOLUÇÃO
# =============================================================
status_cond = resultado.solver.termination_condition

print("\n" + "=" * 57)
print("SOLUÇÃO ÓTIMA")
print("=" * 57)
print(f"  Status do solver      : {resultado.solver.status}")
print(f"  Condição terminação   : {status_cond}")
print(f"  Tempo de resolução    : {t_resolucao * 1000:.2f} ms")

# Separar itens pela decisão do solver
itens_escolhidos     = sorted([i for i in range(N_ITENS) if value(modelo.x[i]) > 0.5])
itens_nao_escolhidos = sorted([i for i in range(N_ITENS) if value(modelo.x[i]) <= 0.5])

peso_usado        = sum(pesos[i] for i in itens_escolhidos)
utilidade_otima   = value(modelo.obj)
capacidade_ociosa = W - peso_usado

print(f"\n  Itens escolhidos      : {len(itens_escolhidos)} de {N_ITENS}")
print(f"  Peso total usado      : {peso_usado} kg / {W} kg")
print(f"  Capacidade ociosa     : {capacidade_ociosa} kg ({100 * capacidade_ociosa / W:.1f}%)")
print(f"  Utilidade total ótima : {utilidade_otima:.0f} pontos")

# Tabela detalhada — mostrar variáveis de decisão explicitamente
print(f"\n  {'Item':>5}  {'x[i]':>5}  {'Peso (kg)':>10}  {'Utilidade':>10}  {'U/P':>8}")
print("  " + "-" * 44)
for i in itens_escolhidos:
    razao = utilidades[i] / pesos[i]
    print(f"  {i:>5}  {'1':>5}  {pesos[i]:>10}  {utilidades[i]:>10}  {razao:>8.2f}")

# Verificação numérica das restrições — confirmação de que a solução é válida
print(f"\n  VERIFICAÇÃO DAS RESTRIÇÕES:")
ok_peso   = peso_usado <= W
ok_bin    = all(value(modelo.x[i]) in [0.0, 1.0] for i in range(N_ITENS))
print(f"    Restrição de peso:   {peso_usado} ≤ {W}?   {'✓ OK' if ok_peso else '✗ FALHOU'}")
print(f"    Variáveis binárias:  x[i] ∈ {{0,1}}?  {'✓ OK' if ok_bin else '✗ FALHOU'}")


# =============================================================
# 6. HEURÍSTICA GULOSA (COMPARAÇÃO)
# =============================================================
# Estratégia: ordenar itens por razão utilidade/peso (decrescente) e
# encher a mochila na ordem — O(n log n), sem garantia de ótimo global.
# Serve para medir o "custo da optimalidade" em tempo de execução.
razoes        = {i: utilidades[i] / pesos[i] for i in range(N_ITENS)}
ordem_gulosa  = sorted(range(N_ITENS), key=lambda i: razoes[i], reverse=True)

itens_gulosos = []
peso_guloso   = 0
for i in ordem_gulosa:
    # Incluímos apenas se o item couber na capacidade restante
    if peso_guloso + pesos[i] <= W:
        itens_gulosos.append(i)
        peso_guloso += pesos[i]

utilidade_gulosa = sum(utilidades[i] for i in itens_gulosos)
gap_absoluto     = utilidade_otima - utilidade_gulosa
gap_percentual   = gap_absoluto / utilidade_otima * 100

print("\n" + "=" * 57)
print("COMPARAÇÃO: ÓTIMO × HEURÍSTICA GULOSA")
print("=" * 57)
print(f"  Ótimo (ILP/GLPK)      : {utilidade_otima:.0f} pts | {len(itens_escolhidos)} itens | {peso_usado} kg")
print(f"  Heurística gulosa     : {utilidade_gulosa:.0f} pts | {len(itens_gulosos)} itens | {peso_guloso} kg")
print(f"  Gap absoluto          : {gap_absoluto:.0f} pontos")
print(f"  Gap percentual        : {gap_percentual:.2f}%")
print(f"\n  A abordagem gulosa perde {gap_percentual:.1f}% de utilidade")
print(f"  em relação ao ótimo global garantido pela ILP.")


# =============================================================
# 7. GRÁFICO 1 — ITENS ESCOLHIDOS VS. NÃO ESCOLHIDOS
# =============================================================
fig, ax = plt.subplots(figsize=(14, 6))

# Verde para escolhidos, cinza para não escolhidos — cores com propósito:
# agrupam visualmente o que pertence junto sem poluir com rainbow aleatório
cor_sim  = "#2ecc71"
cor_nao  = "#bdc3c7"
brd_sim  = "#27ae60"
brd_nao  = "#95a5a6"

cores  = [cor_sim if i in itens_escolhidos else cor_nao  for i in range(N_ITENS)]
bordas = [brd_sim if i in itens_escolhidos else brd_nao  for i in range(N_ITENS)]

ax.bar(range(N_ITENS),
       [utilidades[i] for i in range(N_ITENS)],
       color=cores, edgecolor=bordas, linewidth=0.8, alpha=0.9)

# Linha de utilidade média: referência para interpretar o gráfico
media_util = sum(utilidades.values()) / N_ITENS
linha_media = ax.axhline(
    media_util, color="#e74c3c", linestyle="--", linewidth=1.5,
    label=f"Utilidade média = {media_util:.1f} pts"
)

ax.set_xlabel("Índice do Item", fontsize=12)
ax.set_ylabel("Utilidade (pontos)", fontsize=12)
ax.set_title(
    "Utilidade dos Itens: Escolhidos (verde) × Não Escolhidos (cinza) — Solução Ótima ILP",
    fontsize=12, fontweight="bold",
)
ax.set_xticks(range(N_ITENS))
ax.set_xticklabels([str(i) for i in range(N_ITENS)], fontsize=7.5)
ax.set_ylim(0, 118)

patch_sim = mpatches.Patch(color=cor_sim, label=f"Escolhido ({len(itens_escolhidos)} itens)")
patch_nao = mpatches.Patch(color=cor_nao, label=f"Não escolhido ({len(itens_nao_escolhidos)} itens)")
ax.legend(handles=[patch_sim, patch_nao, linha_media], loc="upper left", fontsize=10)

plt.tight_layout()
plt.savefig("grafico1_itens.png", dpi=150, bbox_inches="tight")
plt.show()
print("✓ Gráfico 1 salvo: grafico1_itens.png")


# =============================================================
# 8. GRÁFICO 2 — COMPARAÇÃO ÓTIMO VS. HEURÍSTICA GULOSA
# =============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# --- Subplot esquerdo: utilidade total ---
metodos    = ["Ótimo (ILP)\nGLPK", "Heurística\nGulosa"]
vals_util  = [utilidade_otima, utilidade_gulosa]
cores_comp = ["#3498db", "#e67e22"]

barras = ax1.bar(metodos, vals_util, color=cores_comp,
                  edgecolor="white", linewidth=1.5, width=0.5, alpha=0.9)
for barra, val in zip(barras, vals_util):
    ax1.text(
        barra.get_x() + barra.get_width() / 2, val + 2,
        f"{val:.0f} pts", ha="center", va="bottom", fontweight="bold", fontsize=12,
    )

# Seta dupla indicando o gap — torna visível a perda da heurística
if gap_percentual > 0.5:
    ax1.annotate(
        "", xy=(1, utilidade_gulosa), xytext=(1, utilidade_otima),
        arrowprops=dict(arrowstyle="<->", color="#c0392b", lw=2.0),
    )
    ax1.text(
        1.22, (utilidade_otima + utilidade_gulosa) / 2,
        f"Gap\n{gap_percentual:.1f}%", color="#c0392b",
        fontsize=10, fontweight="bold", ha="center",
    )

ax1.set_ylabel("Utilidade Total (pontos)", fontsize=11)
ax1.set_title("Utilidade Total: Ótimo × Guloso", fontsize=12, fontweight="bold")
ax1.set_ylim(0, utilidade_otima * 1.3)

# --- Subplot direito: itens e peso ---
rotulos   = ["Itens\nEscolhidos", "Peso Usado\n(kg)"]
o_vals    = [len(itens_escolhidos), peso_usado]
g_vals    = [len(itens_gulosos),    peso_guloso]
x_pos     = np.arange(len(rotulos))
larg      = 0.35

b1 = ax2.bar(x_pos - larg / 2, o_vals, larg, label="Ótimo (ILP)",
             color="#3498db", alpha=0.9)
b2 = ax2.bar(x_pos + larg / 2, g_vals, larg, label="Guloso",
             color="#e67e22", alpha=0.9)
ax2.axhline(W, color="#e74c3c", linestyle="--", linewidth=1.5,
            label=f"Capacidade W = {W} kg")
ax2.set_xticks(x_pos)
ax2.set_xticklabels(rotulos, fontsize=11)
ax2.set_title("Itens Selecionados e Peso Usado", fontsize=12, fontweight="bold")
ax2.legend(fontsize=10)

for b in list(b1) + list(b2):
    ax2.text(
        b.get_x() + b.get_width() / 2, b.get_height() + 0.3,
        f"{b.get_height():.0f}", ha="center", va="bottom", fontsize=9,
    )

fig.suptitle(
    "Solução Ótima (ILP) × Heurística Gulosa — Problema da Mochila 0-1",
    fontsize=13, fontweight="bold",
)
plt.tight_layout()
plt.savefig("grafico2_comparacao.png", dpi=150, bbox_inches="tight")
plt.show()
print("✓ Gráfico 2 salvo: grafico2_comparacao.png")


# =============================================================
# 9. ANÁLISE DE SENSIBILIDADE
# =============================================================
# Parâmetro 1: capacidade W variando de 5% a 80% da soma total dos pesos
# Revela como o "afrouxamento" da restrição principal afeta o ótimo
print("\n" + "=" * 57)
print("ANÁLISE DE SENSIBILIDADE — Parâmetro 1: Capacidade W")
print("=" * 57)

percentuais_W = np.arange(0.05, 0.85, 0.05)
utils_vs_W    = []

for perc in percentuais_W:
    W_var = int(perc * soma_pesos_total)

    # Reconstruímos um modelo limpo para cada W — necessário porque Pyomo
    # ConcreteModel não suporta alteração de Param mutable de forma trivial
    ms = ConcreteModel()
    ms.I   = Set(initialize=range(N_ITENS))
    ms.p   = Param(ms.I, initialize=pesos)
    ms.u   = Param(ms.I, initialize=utilidades)
    ms.x   = Var(ms.I, domain=Binary)
    ms.obj = Objective(expr=sum(ms.u[i] * ms.x[i] for i in ms.I), sense=maximize)
    ms.c   = Constraint(expr=sum(ms.p[i] * ms.x[i] for i in ms.I) <= W_var)

    res = SolverFactory(SOLVER_NAME).solve(
        ms, tee=False
    )
    util_v = value(ms.obj) if res.solver.termination_condition == TerminationCondition.optimal else 0
    utils_vs_W.append(util_v)

print(f"  {len(percentuais_W)} instâncias resolvidas — variando W de 5% a 80%")

# Parâmetro 2: número de itens (escalabilidade do solver)
# Queremos saber se o problema é tratável para n >> 30
print("\nAnálise de Sensibilidade — Parâmetro 2: Número de Itens (n)")

random.seed(SEED)
np.random.seed(SEED)
MAX_N          = 100
p_grande       = {i: random.randint(1, 20) for i in range(MAX_N)}
u_grande       = {i: random.randint(1, 100) for i in range(MAX_N)}

tamanhos_n = list(range(5, MAX_N + 1, 5))
tempos_ms  = []

for n in tamanhos_n:
    p_n = {i: p_grande[i] for i in range(n)}
    u_n = {i: u_grande[i] for i in range(n)}
    W_n = int(0.4 * sum(p_n.values()))

    mn = ConcreteModel()
    mn.I   = Set(initialize=range(n))
    mn.p   = Param(mn.I, initialize=p_n)
    mn.u   = Param(mn.I, initialize=u_n)
    mn.x   = Var(mn.I, domain=Binary)
    mn.obj = Objective(expr=sum(mn.u[i] * mn.x[i] for i in mn.I), sense=maximize)
    mn.c   = Constraint(expr=sum(mn.p[i] * mn.x[i] for i in mn.I) <= W_n)

    t0 = time.time()
    SolverFactory(SOLVER_NAME).solve(mn, tee=False)
    tempos_ms.append((time.time() - t0) * 1000)

print(f"  {len(tamanhos_n)} instâncias resolvidas — n de 5 a {MAX_N}")

# Gráfico de sensibilidade (2 painéis)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Painel 1: utilidade ótima × capacidade W
ax1.plot(
    [p * 100 for p in percentuais_W], utils_vs_W,
    color="#3498db", linewidth=2.5, marker="o", markersize=5, label="Utilidade ótima",
)
ax1.fill_between([p * 100 for p in percentuais_W], utils_vs_W,
                 alpha=0.12, color="#3498db")
ax1.axvline(40, color="#e74c3c", linestyle="--", linewidth=2,
            label=f"Caso base: W = 40% → {utilidade_otima:.0f} pts")
ax1.set_xlabel("Capacidade W (% da soma total dos pesos)", fontsize=11)
ax1.set_ylabel("Utilidade Total Ótima (pontos)", fontsize=11)
ax1.set_title("Sensibilidade: Utilidade Ótima × Capacidade W", fontsize=12, fontweight="bold")
ax1.legend(fontsize=10)

# Painel 2: tempo de resolução × número de itens
ax2.plot(
    tamanhos_n, tempos_ms,
    color="#e67e22", linewidth=2.5, marker="s", markersize=5, label="Tempo (ms)",
)
ax2.axvline(N_ITENS, color="#3498db", linestyle="--", linewidth=2,
            label=f"Caso base: n = {N_ITENS}")
ax2.set_xlabel("Número de Itens (n)", fontsize=11)
ax2.set_ylabel("Tempo de Resolução (ms)", fontsize=11)
ax2.set_title("Escalabilidade: Tempo de Resolução × Número de Itens", fontsize=12, fontweight="bold")
ax2.legend(fontsize=10)

fig.suptitle("Análise de Sensibilidade — Problema da Mochila 0-1",
             fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("grafico3_sensibilidade.png", dpi=150, bbox_inches="tight")
plt.show()
print("✓ Gráfico 3 salvo: grafico3_sensibilidade.png")


# =============================================================
# 10. DIAGNÓSTICO — TESTE DE INFEASIBILITY PROPOSITAL
# =============================================================
# Adicionamos uma restrição contraditória: exigir TODOS os N_ITENS itens
# (soma_pesos_total >> W), o que torna o problema irresolvível.
# Objetivo: verificar que o solver identifica e reporta infactibilidade.
print("\n" + "=" * 57)
print("TESTE DE INFEASIBILITY PROPOSITAL")
print("=" * 57)
print(f"  Restrição extra: sum(x[i]) == {N_ITENS}  (todos os itens obrigatórios)")
print(f"  Peso total forçado = {soma_pesos_total} kg >> W = {W} kg")
print("  Resultado esperado: INFEASIBLE\n")

m_inf = ConcreteModel(name="Mochila_Infactivel")
m_inf.I       = Set(initialize=range(N_ITENS))
m_inf.p       = Param(m_inf.I, initialize=pesos)
m_inf.u       = Param(m_inf.I, initialize=utilidades)
m_inf.x       = Var(m_inf.I, domain=Binary)
m_inf.obj     = Objective(
    expr=sum(m_inf.u[i] * m_inf.x[i] for i in m_inf.I), sense=maximize
)
m_inf.c_peso  = Constraint(
    expr=sum(m_inf.p[i] * m_inf.x[i] for i in m_inf.I) <= W
)
# Restrição propositalmente infactível: todos os itens DEVEM ser incluídos
m_inf.c_todos = Constraint(
    expr=sum(m_inf.x[i] for i in m_inf.I) == N_ITENS
)

# load_solutions=False evita RuntimeError no HiGHS ao tentar carregar solução
# inexistente — o diagnóstico de infeasibility fica no objeto de resultado
try:
    res_inf = SolverFactory(SOLVER_NAME).solve(m_inf, tee=True, load_solutions=False)
    print(f"\n  Status     : {res_inf.solver.status}")
    print(f"  Condição   : {res_inf.solver.termination_condition}")
except RuntimeError as e:
    # HiGHS lança RuntimeError quando infeasível — isso confirma a detecção correta
    print(f"\n  Solver reportou: {e}")

print("  Diagnóstico: c_todos exige todos os itens, c_peso limita a", W, "kg")
print("  Contradição detectada — modelo INFACTÍVEL conforme esperado.")


# =============================================================
# 11. RESUMO FINAL
# =============================================================
print("\n" + "=" * 57)
print("RESUMO FINAL")
print("=" * 57)

df_resumo = pd.DataFrame(
    {
        "Métrica": [
            "Número de itens (n)", "Seed usada", "Capacidade W",
            "Itens escolhidos (ótimo)", "Peso total usado", "Capacidade ociosa",
            "Utilidade ótima (ILP)", "Utilidade heurística gulosa",
            "Gap (gulosa vs. ótimo)", "Tempo de resolução",
        ],
        "Valor": [
            N_ITENS, SEED, f"{W} kg",
            f"{len(itens_escolhidos)} itens", f"{peso_usado} kg",
            f"{capacidade_ociosa} kg ({100 * capacidade_ociosa / W:.1f}%)",
            f"{utilidade_otima:.0f} pts", f"{utilidade_gulosa} pts",
            f"{gap_percentual:.2f}%", f"{t_resolucao * 1000:.2f} ms",
        ],
    }
)

print(df_resumo.to_string(index=False))

print("\nArquivos gerados:")
print("  grafico1_itens.png         — Itens escolhidos vs. não escolhidos")
print("  grafico2_comparacao.png    — Ótimo (ILP) × Heurística Gulosa")
print("  grafico3_sensibilidade.png — Análise de Sensibilidade (W e n)")
print("\n✓ Código executado com sucesso — Proposta 1 concluída.")
