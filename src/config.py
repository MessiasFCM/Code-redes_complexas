"""Caminhos e parâmetros do pipeline."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "ml-25m"
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIG = RESULTS / "figures"
TAB = RESULTS / "tables"


def ensureDirs():
    for folder in (PROC, FIG, TAB):
        folder.mkdir(parents=True, exist_ok=True)


# Rede
TAU_MAIN = 4.0                 # nota mínima para contar como like
TAU_GRID = [3.5, 4.0, 4.5]     # limiares testados na rede ingênua
MIN_LIKES = 100                # filmes com menos likes ficam fora da projeção
K_GRID = [10, 25, 50, 100, 250, 500, 1000, 2500]  # mínimo de usuários em comum (rede ingênua)
ALPHA = 0.01                   # nível do teste do backbone (com Bonferroni)
K_MIN_BACKBONE = 10            # só testa pares com pelo menos 10 usuários em comum

# Comunidades
MIN_COMM = 20                  # grupos menores não contam como comunidade
LOUVAIN_RUNS = 50
CONSENSUS_RUNS = 20
CONSENSUS_THRESHOLD = 0.5
CONSENSUS_MAX_ITER = 10
SUB_RUNS = 30                  # execuções dentro de cada comunidade
LEIDEN_RUNS = 20
ERA_SPLIT = 2000               # partição por época: antes/depois deste ano

# Centralidade
N_PROCS = max(1, (os.cpu_count() or 2) - 2)
DEGREE_BINS = 50               # faixas de grau da mediana condicional
BRIDGE_MIN_DEGREE = 100        # grau mínimo para ser filme-ponte
KNN_LAYOUT = 10                # vizinhos usados no desenho da rede

# Espalhamento
SPREAD_RUNS = 400
SPREAD_TOP = 20                # sementes por estratégia
SPREAD_P_MULT = [1.0, 2.0, 4.0]
SPREAD_MAX_STEPS = 40
SPREAD_MATCH_POOL = 30         # o controle sai dos 30 filmes de grau mais próximo
WALK_LENGTH = 10
WALKS_PER_NODE = 20

# Robustez
ROBUST_TAUS = [3.5, 4.5]
ROBUST_MIN_LIKES = [50, 200]
ROBUST_WINDOW = (2014, 2019)   # janela de datas de avaliação
ROBUST_FDR = 0.01
ROBUST_RUNS = 30

SEED = 42

# Nome de cada comunidade, preso a um filme dela (movieId).
# Assim o nome continua certo mesmo se a numeração mudar.
COMMUNITY_ANCHORS = {
    858: "clássicos e cinema de autor",        # The Godfather
    260: "comercial dos anos 80 e 90",         # Star Wars IV
    4993: "blockbusters recentes",             # O Senhor dos Anéis 1
    296: "independente e de prestígio",        # Pulp Fiction
}
SUBCOMMUNITY_ANCHORS = {
    608: "independentes dos anos 90",          # Fargo
    858: "cinema de autor e Nova Hollywood",   # The Godfather
    912: "clássicos de Hollywood",             # Casablanca
    356: "sucessos dos anos 90",               # Forrest Gump
    1270: "comédia e aventura dos anos 80",    # De Volta para o Futuro
    1721: "romance e comédia romântica",       # Titanic
    1214: "ficção científica e terror",        # Alien
    1580: "ação de grande orçamento",          # MIB
    364: "animação e família",                 # O Rei Leão
    58559: "blockbusters dos anos 2010",       # The Dark Knight
    4993: "franquias de ação e fantasia",      # O Senhor dos Anéis 1
    4886: "família e comédia romântica",       # Monstros S.A.
    71535: "terror recente",                   # Zumbilândia
    296: "cult dos anos 90 e indie",           # Pulp Fiction
    81845: "prestígio e Oscar",                # O Discurso do Rei
    5618: "anime e cult internacional",        # A Viagem de Chihiro
}
