"""Etapa 5: refaz o consenso em 7 variantes de modelagem e compara com a partição principal.

A comparação usa os filmes em comum (NMI e melhor Jaccard de cada comunidade).
O piso de ruído é a NMI entre dois consensos da mesma rede (calculado no s03).
"""
import json
import time

import igraph as ig
import numpy as np
import pandas as pd

import communities as cm
from config import (CONSENSUS_MAX_ITER, CONSENSUS_RUNS, CONSENSUS_THRESHOLD, MIN_COMM, MIN_LIKES,
                    PROC, RESULTS, ROBUST_MIN_LIKES, ROBUST_RUNS, ROBUST_TAUS, ROBUST_WINDOW, SEED,
                    TAB, TAU_MAIN, ensureDirs)
from s02_projection import bicmBackbone, cooccurrence, selectMovies


def analyzeVariant(name, description, graph, movieIds, weights, reference, movies, extra):
    weights = None if weights is None else [float(w) for w in weights]
    partitions, modularities = cm.runMany(graph, ROBUST_RUNS, SEED, weights)
    membership, consensusInfo = cm.consensus(graph, partitions, SEED, CONSENSUS_RUNS,
                                             CONSENSUS_THRESHOLD, CONSENSUS_MAX_ITER, weights)
    sizes = np.bincount(membership)
    inMain = np.isin(movieIds, reference.index)
    mainComm = reference.loc[movieIds[inMain]].values
    variantComm = membership[inMain]

    # melhor Jaccard de cada comunidade principal
    jaccards = {}
    for c in np.unique(mainComm):
        isC = mainComm == c
        if isC.sum() < MIN_COMM:
            continue
        overlap = np.bincount(variantComm[isC], minlength=len(sizes))
        variantSizes = np.bincount(variantComm, minlength=len(sizes))
        jaccards[f"jaccard_C{c}"] = float((overlap / (isC.sum() + variantSizes - overlap)).max())

    pairNmi = [cm.nmi(partitions[a], partitions[b])
               for a in range(len(partitions)) for b in range(a + 1, len(partitions))]
    nMovies = len(movieIds)
    summary = {"variante": name, "descricao": description, **extra, "n_movies": int(nMovies),
               "E": int(graph.ecount()), "density": 2 * graph.ecount() / (nMovies * (nMovies - 1)),
               "modularity_consensus": float(graph.modularity(membership, weights=weights)),
               "modularity_runs_mean": float(modularities.mean()),
               "nmi_between_runs_mean": float(np.mean(pairNmi)),
               "n_communities_ge_min": int((sizes >= MIN_COMM).sum()),
               "consensus_converged": consensusInfo["converged"],
               "frac_movies_in_main": float(inMain.mean()),
               "frac_main_movies_present": float(np.isin(reference.index.values, movieIds).mean()),
               "nmi_vs_main": float(cm.nmi(variantComm, mainComm)), **jaccards}

    # perfil de cada comunidade da variante
    meta = movies.set_index("movieId").loc[movieIds]
    rows = []
    for c in np.argsort(-sizes, kind="stable"):
        if sizes[c] < MIN_COMM:
            continue
        isC = membership == c
        sub = meta[isC]
        mainShare = reference.reindex(movieIds[isC]).value_counts(normalize=True)
        rows.append({
            "variante": name, "comunidade": int(c), "n_movies": int(isC.sum()),
            "median_year": float(sub.year.median()), "mean_rating": float(sub.mean_rating.mean()),
            "principal_correspondente": ", ".join(f"C{int(k)} ({v:.0%})" for k, v in mainShare.head(2).items()),
            "top_movies": " | ".join(sub.sort_values("n_likes", ascending=False).title.head(5)),
        })
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in summary.items()})
    return summary, rows


def rebuildBackbone(ratings, movieIds, tau, method="bonferroni"):
    coLikes, nUsers, nLikes, userDegree = cooccurrence(ratings, movieIds, tau)
    edges, info = bicmBackbone(coLikes, userDegree, method)
    del coLikes
    graph = ig.Graph(n=len(movieIds), edges=list(zip(edges.i.tolist(), edges.j.tolist())))
    return graph, {"users": int(nUsers), "likes": int(nLikes), "p_threshold": info["p_threshold"]}


def main():
    start = time.time()
    ensureDirs()
    ratings = pd.read_parquet(PROC / "ratings.parquet")
    movies = pd.read_parquet(PROC / "movies.parquet")
    mainNodes = pd.read_parquet(PROC / "nodes_annotated.parquet")
    reference = mainNodes.set_index("movieId").community
    mainIds = mainNodes.movieId.values.astype(np.int32)
    assert np.all(np.diff(mainIds) > 0)
    summaries, rows = [], []

    def add(result):
        summaries.append(result[0])
        rows.extend(result[1])
        print(f"  ({time.time() - start:.0f}s)")

    # 1) mesmo backbone, ponderado pela razão observado/esperado
    edges = pd.read_parquet(PROC / "edges_backbone.parquet")
    graph = ig.Graph(n=len(mainIds), edges=list(zip(edges.i.tolist(), edges.j.tolist())))
    add(analyzeVariant("ponderada", "Louvain ponderado (observado/esperado)", graph, mainIds,
                       edges.ratio_obs_exp.values.astype(float), reference, movies, {"tau": TAU_MAIN}))

    # 2) FDR no lugar de Bonferroni
    graph, extra = rebuildBackbone(ratings, mainIds, TAU_MAIN, "fdr")
    add(analyzeVariant("FDR", "Benjamini-Hochberg no lugar de Bonferroni", graph, mainIds, None,
                       reference, movies, {"tau": TAU_MAIN, **extra}))

    # 3) outro limiar de like, mesmos filmes
    for tau in ROBUST_TAUS:
        graph, extra = rebuildBackbone(ratings, mainIds, tau)
        add(analyzeVariant(f"tau={tau}", "limiar de like diferente, mesmos filmes", graph, mainIds, None,
                           reference, movies, {"tau": tau, **extra}))

    # 4) outro mínimo de likes
    for minLikes in ROBUST_MIN_LIKES:
        ids = selectMovies(movies, minLikes).movieId.values.astype(np.int32)
        graph, extra = rebuildBackbone(ratings, ids, TAU_MAIN)
        add(analyzeVariant(f"MIN_LIKES={minLikes}", "outro corte de likes mínimos", graph, ids, None,
                           reference, movies, {"tau": TAU_MAIN, **extra}))

    # 5) só avaliações feitas dentro da janela
    firstYear, lastYear = ROBUST_WINDOW
    window = ratings[(ratings.ryear >= firstYear) & (ratings.ryear <= lastYear)]
    likesInWindow = window[window.rating >= TAU_MAIN].groupby("movieId").size()
    hasYear = movies.set_index("movieId").year.reindex(likesInWindow.index).notna()
    ids = np.sort(likesInWindow[(likesInWindow >= MIN_LIKES) & hasYear].index.values.astype(np.int32))
    graph, extra = rebuildBackbone(window, ids, TAU_MAIN)
    add(analyzeVariant(f"janela {firstYear}-{lastYear}", "só avaliações feitas na janela", graph, ids, None,
                       reference, movies, {"tau": TAU_MAIN, **extra}))

    mainStats = json.loads((RESULTS / "network_metrics.json").read_text(encoding="utf-8"))["communities"]
    noiseFloor = mainStats["nmi_consensus_vs_independent_consensus"]
    summary = pd.DataFrame(summaries)
    summary["piso_ruido_nmi"] = noiseFloor
    summary.to_csv(TAB / "robustez_resumo.csv", index=False)
    pd.DataFrame(rows).to_csv(TAB / "robustez_comunidades.csv", index=False)
    with open(RESULTS / "robustness.json", "w", encoding="utf-8") as f:
        json.dump({"noise_floor_nmi": noiseFloor, "noise_floor_recovery": mainStats["recovery"],
                   "variants": summaries}, f, indent=2, ensure_ascii=False, default=float)
    print(f"ok ({time.time() - start:.0f}s)")


if __name__ == "__main__":
    main()
