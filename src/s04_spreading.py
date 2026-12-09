"""Etapa 4: espalhamento no backbone (cascata independente e passeio aleatório).

Cada estratégia de sementes é comparada com um controle de mesmo grau,
para separar o efeito de "ser ponte" do efeito de "ter grau alto".
"""
import json
import time

import numpy as np
import pandas as pd

from config import (BRIDGE_MIN_DEGREE, MIN_COMM, PROC, RESULTS, SEED, SPREAD_MATCH_POOL,
                    SPREAD_MAX_STEPS, SPREAD_P_MULT, SPREAD_RUNS, SPREAD_TOP, TAB, WALK_LENGTH,
                    WALKS_PER_NODE, ensureDirs)

EXTINCTION_FRAC = 0.01   # cascata extinta: terminou com menos de 1% dos filmes


def toCsr(n, edges):
    """Lista de adjacência compacta: vizinhos de v em neighbors[ptr[v]:ptr[v + 1]]."""
    src = np.concatenate([edges.i.values, edges.j.values])
    dst = np.concatenate([edges.j.values, edges.i.values])
    order = np.argsort(src, kind="stable")
    ptr = np.zeros(n + 1, dtype=np.int64)
    np.add.at(ptr, src[order] + 1, 1)
    return np.cumsum(ptr), dst[order]


def neighborsOf(ptr, neighbors, frontier):
    """Todos os vizinhos dos vértices da fronteira, concatenados."""
    lengths = ptr[frontier + 1] - ptr[frontier]
    total = int(lengths.sum())
    if total == 0:
        return np.empty(0, dtype=neighbors.dtype)
    offsets = np.repeat(ptr[frontier] - np.r_[0, np.cumsum(lengths)[:-1]], lengths)
    return neighbors[np.arange(total) + offsets]


def runCascade(ptr, neighbors, seed, prob, rng, commIndex, nComm, maxSteps):
    """Uma cascata independente. commIndex é -1 para filmes fora das comunidades grandes.

    Retorna as curvas de tamanho e de comunidades alcançadas e a contagem final por comunidade.
    """
    n = len(ptr) - 1
    active = np.zeros(n, bool)
    active[seed] = True
    frontier = np.array([seed])
    perComm = np.zeros(nComm, np.int64)
    if commIndex[seed] >= 0:
        perComm[commIndex[seed]] += 1
    sizeCurve = np.empty(maxSteps + 1, np.int64)
    commCurve = np.empty(maxSteps + 1, np.int64)
    size, reached = 1, int((perComm > 0).sum())
    for t in range(maxSteps + 1):
        sizeCurve[t], commCurve[t] = size, reached
        if len(frontier) == 0:
            sizeCurve[t:], commCurve[t:] = size, reached
            break
        tries = neighborsOf(ptr, neighbors, frontier)
        tries = tries[rng.random(len(tries)) < prob]
        newOnes = np.unique(tries[~active[tries]])
        active[newOnes] = True
        frontier = newOnes
        comms = commIndex[newOnes]
        perComm += np.bincount(comms[comms >= 0], minlength=nComm)
        size += len(newOnes)
        reached = int((perComm > 0).sum())
    return sizeCurve, commCurve, perComm


def normalizedEntropy(counts, nComm):
    total = counts.sum(1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.where(total > 0, counts / np.maximum(total, 1), 0)
        entropy = -np.where(share > 0, share * np.log(share), 0).sum(1)
    return entropy / np.log(nComm)


def randomWalks(ptr, neighbors, starts, length, rng):
    """Passeios simultâneos; retorna a posição de cada passeio em cada passo."""
    current = starts.copy()
    path = np.empty((len(current), length + 1), np.int64)
    path[:, 0] = current
    for t in range(1, length + 1):
        degree = ptr[current + 1] - ptr[current]
        current = neighbors[ptr[current] + (rng.random(len(current)) * degree).astype(np.int64)]
        path[:, t] = current
    return path


def distinctPerRow(matrix):
    """Quantos valores distintos (>= 0) há em cada linha."""
    ordered = np.sort(matrix, 1)
    isNew = np.c_[np.ones(len(ordered), bool), ordered[:, 1:] != ordered[:, :-1]] & (ordered >= 0)
    return isNew.sum(1)


def matchedPool(degree, seeds, candidates, poolSize):
    """Para cada semente, os candidatos de grau mais próximo (fora do conjunto de sementes)."""
    others = np.setdiff1d(candidates, seeds)
    pools = {}
    for s in seeds:
        gap = np.abs(degree[others] - degree[s])
        pools[int(s)] = others[np.lexsort((others, gap))[:poolSize]]
    return pools


def stdError(values):
    values = np.asarray(values, float)
    return float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else np.nan


def summarize(sizes, comms, counts, n, nComm):
    finalSize, finalComms = sizes[:, -1], comms[:, -1]
    survived = finalSize >= EXTINCTION_FRAC * n
    entropy = normalizedEntropy(counts, nComm)
    anySurvived = survived.any()
    return {
        "tamanho_medio": finalSize.mean() / n, "tamanho_ep": stdError(finalSize / n),
        "comunidades_media": finalComms.mean(), "comunidades_ep": stdError(finalComms),
        "frac_extintas": float(1 - survived.mean()), "n_sobreviventes": int(survived.sum()),
        "tamanho_sobreviventes": finalSize[survived].mean() / n if anySurvived else np.nan,
        "comunidades_sobreviventes": finalComms[survived].mean() if anySurvived else np.nan,
        "comunidades_sobreviventes_ep": stdError(finalComms[survived]) if survived.sum() > 1 else np.nan,
        "entropia_media": entropy.mean(), "entropia_ep": stdError(entropy),
        "entropia_sobreviventes": entropy[survived].mean() if anySurvived else np.nan,
    }


def main():
    start = time.time()
    ensureDirs()
    nodes = pd.read_parquet(PROC / "nodes_annotated.parquet")
    edges = pd.read_parquet(PROC / "edges_backbone.parquet")
    n = len(nodes)
    ptr, neighbors = toCsr(n, edges)
    degree = np.diff(ptr)
    membership = nodes.community.values
    sizes = np.bincount(membership)
    bigComms = np.where(sizes >= MIN_COMM)[0]
    nComm = len(bigComms)
    remap = np.full(len(sizes), -1)
    remap[bigComms] = np.arange(nComm)
    commIndex = remap[membership]
    connected = np.where(degree > 0)[0]
    rng = np.random.default_rng(SEED)

    meanDeg, meanDegSq = degree.mean(), (degree.astype(float) ** 2).mean()
    pCritical = meanDeg / (meanDegSq - meanDeg)   # limiar epidêmico aproximado

    medianLikes = nodes.n_likes.median()
    canBeBridge = (nodes.degree >= BRIDGE_MIN_DEGREE) & (nodes.betw_resid_deg > 0)
    unpopular = (nodes.n_likes <= medianLikes) & (nodes.degree > 0)
    strategies = {
        "maior betweenness": nodes.nlargest(SPREAD_TOP, "betweenness").node.values,
        "maior grau": nodes.nlargest(SPREAD_TOP, "degree").node.values,
        "mais populares": nodes.nlargest(SPREAD_TOP, "n_likes").node.values,
        "maior participação": nodes[canBeBridge].nlargest(SPREAD_TOP, "participation").node.values,
        "betweenness alta e pouco populares": nodes[unpopular].nlargest(SPREAD_TOP, "betweenness").node.values,
        "aleatória": None,
    }
    seedRows = []
    for name, seeds in strategies.items():
        if seeds is None:
            continue
        for v in seeds:
            seedRows.append({"estrategia": name, "title": nodes.title[v], "degree": int(degree[v]),
                             "n_likes": int(nodes.n_likes[v]), "participation": nodes.participation[v],
                             "betweenness_norm": nodes.betweenness_norm[v], "community": int(membership[v])})
    pd.DataFrame(seedRows).to_csv(TAB / "espalhamento_sementes.csv", index=False)

    # sementes sorteadas para cada execução (estratégia e controle de mesmo grau)
    seedDraws = {}
    for name, seeds in strategies.items():
        if seeds is None:
            seedDraws[(name, "estratégia")] = rng.choice(connected, SPREAD_RUNS)
            continue
        draw = rng.choice(seeds, SPREAD_RUNS)
        pools = matchedPool(degree, seeds, connected, SPREAD_MATCH_POOL)
        control = np.array([rng.choice(pools[int(v)]) for v in draw])
        seedDraws[(name, "estratégia")] = draw
        seedDraws[(name, "controle por grau")] = control

    # Cascata
    rows, diffRows, curveRows = [], [], []
    for mult in SPREAD_P_MULT:
        prob = min(1.0, mult * pCritical)
        finals = {}
        for (name, group), seeds in seedDraws.items():
            runRng = np.random.default_rng([SEED, int(mult * 100), len(rows)])
            results = [runCascade(ptr, neighbors, s, prob, runRng, commIndex, nComm, SPREAD_MAX_STEPS)
                       for s in seeds]
            sizeCurves = np.array([r[0] for r in results])
            commCurves = np.array([r[1] for r in results])
            counts = np.array([r[2] for r in results])
            finals[(name, group)] = (sizeCurves[:, -1], commCurves[:, -1])
            rows.append({"p_mult_pc": mult, "p": prob, "estrategia": name, "grupo": group,
                         "grau_mediano_sementes": float(np.median(degree[seeds])),
                         **summarize(sizeCurves, commCurves, counts, n, nComm)})
            for t in range(SPREAD_MAX_STEPS + 1):
                curveRows.append({"p_mult_pc": mult, "estrategia": name, "grupo": group, "passo": t,
                                  "comunidades_media": commCurves[:, t].mean(),
                                  "comunidades_ep": stdError(commCurves[:, t]),
                                  "tamanho_medio": sizeCurves[:, t].mean() / n})
        for name in strategies:
            if (name, "controle por grau") not in finals:
                continue
            stratSize, stratComms = finals[(name, "estratégia")]
            ctrlSize, ctrlComms = finals[(name, "controle por grau")]
            diffRows.append({"p_mult_pc": mult, "estrategia": name,
                             "dif_comunidades": float((stratComms - ctrlComms).mean()),
                             "dif_comunidades_ep": stdError(stratComms - ctrlComms),
                             "dif_tamanho": float((stratSize - ctrlSize).mean() / n),
                             "dif_tamanho_ep": stdError((stratSize - ctrlSize) / n)})
        print(f"cascata p={mult:g}·p_c ok ({time.time() - start:.0f}s)")
    pd.DataFrame(rows).to_csv(TAB / "espalhamento_cascata.csv", index=False)
    pd.DataFrame(diffRows).to_csv(TAB / "espalhamento_cascata_diferencas.csv", index=False)
    pd.DataFrame(curveRows).to_csv(TAB / "fig_cascata_curvas.csv", index=False)

    # Passeio: chance de continuar na comunidade de origem
    starts = np.repeat(connected, WALKS_PER_NODE)
    path = randomWalks(ptr, neighbors, starts, WALK_LENGTH, rng)
    sameComm = membership[path] == membership[starts][:, None]
    walkRows, walkCurveRows = [], []
    for c in bigComms:
        fromC = membership[starts] == c
        equilibrium = degree[membership == c].sum() / degree.sum()
        curve = sameComm[fromC].mean(0)
        walkRows.append({"community": int(c), "n_inicios": int(fromC.sum()),
                         "prob_passo1": curve[1], "prob_passo3": curve[3],
                         "prob_passo10": curve[WALK_LENGTH], "prob_estacionaria": equilibrium,
                         "razao_passo10_estacionaria": curve[WALK_LENGTH] / equilibrium})
        for t in range(WALK_LENGTH + 1):
            walkCurveRows.append({"community": int(c), "passo": t, "prob": curve[t],
                                  "ep": stdError(sameComm[fromC][:, t]), "prob_estacionaria": equilibrium})

    # Passeio a partir das sementes de cada estratégia
    for (name, group), seeds in seedDraws.items():
        walkStarts = np.repeat(seeds, WALKS_PER_NODE)
        seedPath = randomWalks(ptr, neighbors, walkStarts, WALK_LENGTH, rng)
        distinct = distinctPerRow(commIndex[seedPath])
        leftAtStep1 = membership[seedPath[:, 1]] != membership[seedPath[:, 0]]
        walkRows.append({"community": np.nan, "estrategia": name, "grupo": group,
                         "n_inicios": len(walkStarts),
                         "comunidades_distintas_10_passos": distinct.mean(),
                         "comunidades_distintas_ep": stdError(distinct),
                         "prob_sair_no_passo1": float(leftAtStep1.mean())})
    pd.DataFrame(walkRows).to_csv(TAB / "espalhamento_passeio.csv", index=False)
    pd.DataFrame(walkCurveRows).to_csv(TAB / "fig_passeio_curvas.csv", index=False)

    with open(RESULTS / "spreading_meta.json", "w", encoding="utf-8") as f:
        json.dump({"p_c": pCritical, "mean_degree": meanDeg, "second_moment_degree": meanDegSq,
                   "n_valid_communities": nComm, "runs_per_group": SPREAD_RUNS,
                   "seed_set_size": SPREAD_TOP, "match_pool": SPREAD_MATCH_POOL,
                   "max_steps": SPREAD_MAX_STEPS, "extinction_frac": EXTINCTION_FRAC,
                   "walk_length": WALK_LENGTH, "walks_per_node": WALKS_PER_NODE,
                   "p_multipliers": SPREAD_P_MULT}, f, indent=2, ensure_ascii=False)
    print(pd.DataFrame(diffRows).to_string())
    print(f"ok ({time.time() - start:.0f}s)")


if __name__ == "__main__":
    main()
