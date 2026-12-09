"""Etapa 2: projeção filme-filme, backbone BiCM e redes de comparação.

C = B^T B, onde C[i, j] é o número de usuários que gostaram de i e de j.
As matrizes são densas: funciona bem para ~7 mil filmes, não para 30 mil.
"""
import json
import random
import time

import igraph as ig
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.special import gammaln, pdtrc
from scipy.stats import hypergeom, spearmanr

from config import (ALPHA, K_GRID, K_MIN_BACKBONE, MIN_LIKES, PROC, RESULTS, SEED, TAB,
                    TAU_GRID, TAU_MAIN, ensureDirs)

LOUVAIN_MAX_EDGES = 8_000_000  # acima disso não calcula a modularidade da grade


def selectMovies(movies, minLikes):
    chosen = movies[(movies.n_likes >= minLikes) & movies.year.notna()]
    return chosen.sort_values("movieId").reset_index(drop=True)


def cooccurrence(ratings, movieIds, tau):
    """Retorna C, nº de usuários com like, nº de likes e grau de cada usuário."""
    likes = ratings[(ratings.rating >= tau) & ratings.movieId.isin(movieIds)]
    col = np.searchsorted(movieIds, likes.movieId.values)
    users, row = np.unique(likes.userId.values, return_inverse=True)
    bipartite = sp.csr_matrix((np.ones(len(likes), dtype=np.float32), (row, col)),
                              shape=(len(users), len(movieIds)))
    coLikes = (bipartite.T @ bipartite).toarray()
    userDegree = np.asarray(bipartite.sum(1)).ravel().astype(np.int64)
    return np.rint(coLikes).astype(np.int32), len(users), len(likes), userDegree


def gini(values):
    values = np.sort(np.asarray(values, dtype=float))
    if values.sum() == 0:
        return np.nan
    n = len(values)
    cum = np.cumsum(values)
    return (n + 1 - 2 * (cum / cum[-1]).sum()) / n


def louvainModularity(edges, n, runs=3):
    """Melhor de três execuções do Louvain."""
    graph = ig.Graph(n=n, edges=edges)
    best = None
    for r in range(runs):
        ig.set_random_number_generator(random.Random(SEED + r))
        part = graph.community_multilevel()
        if best is None or part.modularity > best.modularity:
            best = part
    return best.modularity, int((np.array(best.sizes()) >= 10).sum())


def graphMetrics(adj, popularity, withLouvain=True):
    """Métricas de uma rede dada pela matriz de adjacência 0/1.

    clustering_deg2: média só dos vértices com grau >= 2.
    clustering_zero: média de todos (grau < 2 conta como 0).
    """
    n = adj.shape[0]
    degree = adj.sum(1, dtype=np.float64)
    nEdges = degree.sum() / 2
    active = degree > 0
    _, compLabel = connected_components(sp.csr_matrix(adj), directed=False)
    giantSize = np.bincount(compLabel).max()
    triangles = ((adj @ adj) * adj).sum(1, dtype=np.float64) / 2
    triples = degree * (degree - 1) / 2
    with np.errstate(invalid="ignore", divide="ignore"):
        localClust = np.where(degree >= 2, triangles / triples, np.nan)

    metrics = {
        "N_active": int(active.sum()), "frac_isolated": float(1 - active.mean()),
        "E": int(nEdges), "density": float(nEdges / (n * (n - 1) / 2)),
        "mean_degree": float(degree[active].mean()) if active.any() else 0.0,
        "max_degree_frac": float(degree.max() / (n - 1)), "gini_degree": float(gini(degree)),
        "giant_frac": float(giantSize / n),
        "clustering_deg2": float(np.nanmean(localClust)) if np.isfinite(localClust).any() else np.nan,
        "clustering_zero": float(np.nan_to_num(localClust).mean()),
        "transitivity": float(triangles.sum() / triples.sum()) if triples.sum() > 0 else np.nan,
        "spearman_degree_popularity": float(spearmanr(degree[active], popularity[active]).statistic)
        if active.sum() > 2 else np.nan,
    }
    if withLouvain and 0 < nEdges <= LOUVAIN_MAX_EDGES:
        edgeList = np.vstack(np.nonzero(np.triu(adj, 1))).T
        metrics["modularity"], metrics["n_communities_ge10"] = louvainModularity(edgeList, n)
    else:
        metrics["modularity"], metrics["n_communities_ge10"] = np.nan, np.nan
    return metrics


def adjacency(n, src, dst):
    adj = np.zeros((n, n), dtype=np.float32)
    adj[src, dst] = 1
    adj[dst, src] = 1
    return adj


# Testes estatísticos

def logBinom(a, b):
    return gammaln(a + 1) - gammaln(b + 1) - gammaln(a - b + 1)


def hypergeomLogSfUpper(c, nUsers, kI, kJ):
    """Limite superior de log P(X >= c) para X hipergeométrica.

    Como a razão pmf(x+1)/pmf(x) = r decresce em x, acima da moda vale
    P(X >= c) <= pmf(c) / (1 - r(c)). É O(1) por par.
    """
    c = c.astype(np.float64)
    kI = kI.astype(np.float64)
    kJ = kJ.astype(np.float64)
    logPmf = logBinom(kI, c) + logBinom(nUsers - kI, kJ - c) - logBinom(nUsers, kJ)
    ratio = (kI - c) * (kJ - c) / ((c + 1) * (nUsers - kI - kJ + c + 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        bound = logPmf - np.log1p(-ratio)
    return np.where(ratio < 1, np.minimum(bound, 0.0), 0.0)


def candidatePairs(coLikes):
    n = coLikes.shape[0]
    iu, ju = np.triu_indices(n, 1)
    c = coLikes[iu, ju]
    enough = c >= K_MIN_BACKBONE
    return iu[enough], ju[enough], c[enough].astype(np.int64)


def hypergeomTest(coLikes, nUsers):
    likes = np.diag(coLikes).astype(np.int64)
    iu, ju, c = candidatePairs(coLikes)
    expected = likes[iu] * likes[ju] / nUsers
    above = c > expected
    iu, ju, c, expected = iu[above], ju[above], c[above], expected[above]
    logP = np.empty(len(c))
    chunk = 2_000_000
    for s in range(0, len(c), chunk):
        part = slice(s, s + chunk)
        logP[part] = hypergeomLogSfUpper(c[part], nUsers, likes[iu[part]], likes[ju[part]])
    return iu, ju, c, expected, logP


def validateHypergeomBound(coLikes, nUsers, nSample=2000):
    """Confere o limite contra o p-valor exato do scipy numa amostra de pares."""
    likes = np.diag(coLikes).astype(np.int64)
    iu, ju, c, _, upper = hypergeomTest(coLikes, nUsers)
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(c), size=min(nSample, len(c)), replace=False)
    exact = hypergeom.logsf(c[idx] - 1, nUsers, likes[iu[idx]], likes[ju[idx]])
    ok = np.isfinite(exact) & (exact > -700)  # evita o underflow do scipy
    gap = upper[idx][ok] - exact[ok]
    return {"n_pairs_sampled": int(len(idx)), "n_pairs_compared": int(ok.sum()),
            "always_conservative": bool((gap >= -1e-9).all()),
            "median_gap_logp": float(np.median(gap)), "max_gap_logp": float(gap.max()),
            "p90_gap_logp": float(np.quantile(gap, 0.9))}


def fitBicm(userDegree, movieDegree, tol=1e-10, maxIter=10_000):
    """Ajusta o BiCM: p(u gosta de i) = x_u y_i / (1 + x_u y_i).

    Quem tem o mesmo grau tem o mesmo parâmetro, então a iteração roda
    sobre as classes de grau.
    """
    uDeg, uCount = np.unique(userDegree, return_counts=True)
    mDeg, mCount = np.unique(movieDegree, return_counts=True)
    uDeg, mDeg = uDeg.astype(float), mDeg.astype(float)
    x = uDeg / np.sqrt(uDeg @ uCount)
    y = mDeg / np.sqrt(uDeg @ uCount)
    for it in range(maxIter):
        xNew = uDeg / ((mCount * y / (1 + np.outer(x, y))).sum(1))
        yNew = mDeg / ((uCount[:, None] * xNew[:, None] / (1 + np.outer(xNew, y))).sum(0))
        err = max(np.abs(xNew / x - 1).max(), np.abs(yNew / y - 1).max())
        x, y = xNew, yNew
        if err < tol:
            break
    classProb = np.outer(x, y)
    classProb = classProb / (1 + classProb)
    info = {"iterations": it + 1, "user_classes": len(uDeg), "movie_classes": len(mDeg),
            "max_abs_err_user_degree": float(np.abs((classProb * mCount).sum(1) - uDeg).max()),
            "max_abs_err_movie_degree": float(np.abs((classProb * uCount[:, None]).sum(0) - mDeg).max())}
    prob = np.outer(x, y[np.searchsorted(mDeg, movieDegree.astype(float))])
    return prob / (1 + prob), uCount, info


def bicmTest(coLikes, userDegree):
    """p-valor pela cauda da Poisson(mu), que limita a Poisson-binomial (Hoeffding 1956)."""
    likes = np.diag(coLikes).astype(np.int64)
    prob, uCount, info = fitBicm(userDegree, likes)
    mu = (prob * uCount[:, None]).T @ prob
    iu, ju, c = candidatePairs(coLikes)
    expected = mu[iu, ju]
    above = c >= expected + 1
    iu, ju, c, expected = iu[above], ju[above], c[above], expected[above]
    with np.errstate(divide="ignore"):
        logP = np.log(pdtrc(c - 1, expected))
    return iu, ju, c, expected, logP, info


def significantMask(logP, n, method="bonferroni", alpha=ALPHA):
    """Arestas significativas; o número de testes é o de todos os pares."""
    nTests = n * (n - 1) // 2
    if method == "bonferroni":
        return logP < np.log(alpha / nTests), {"p_threshold": alpha / nTests}
    # Benjamini-Hochberg
    order = np.argsort(logP, kind="stable")
    ranks = np.arange(1, len(order) + 1)
    passes = logP[order] <= np.log(ranks) - np.log(nTests) + np.log(alpha)
    if not passes.any():
        return np.zeros(len(logP), bool), {"p_threshold": 0.0}
    cutoff = logP[order][np.nonzero(passes)[0].max()]
    return logP <= cutoff, {"p_threshold": float(np.exp(cutoff))}


def bicmBackbone(coLikes, userDegree, method="bonferroni"):
    n = coLikes.shape[0]
    likes = np.diag(coLikes).astype(np.int64)
    iu, ju, c, expected, logP, info = bicmTest(coLikes, userDegree)
    keep, threshold = significantMask(logP, n, method)
    info.update(threshold)
    i, j, c, expected = iu[keep], ju[keep], c[keep], expected[keep]
    edges = pd.DataFrame({
        "i": i.astype(np.int32), "j": j.astype(np.int32),
        "co_likes": c.astype(np.int32),
        "expected_bicm": expected.astype(np.float32),
        "ratio_obs_exp": (c / expected).astype(np.float32),
        "jaccard": (c / (likes[i] + likes[j] - c)).astype(np.float32),
        "neglog10_p": np.minimum(-logP[keep] / np.log(10), 400).astype(np.float32),
    })
    info.update({"method": method, "n_pairs_tested": int(len(logP)),
                 "n_tests": int(n * (n - 1) // 2), "n_edges": int(keep.sum()),
                 "median_ratio_obs_exp": float(np.median(c / expected))})
    return edges, info


def topPairs(score, iu, ju, nEdges):
    """Os nEdges pares de maior escore (empate: menor (i, j) primeiro)."""
    order = np.lexsort((ju, iu, -score))[:nEdges]
    return iu[order].astype(np.int32), ju[order].astype(np.int32)


def main():
    start = time.time()
    ensureDirs()
    ratings = pd.read_parquet(PROC / "ratings.parquet")
    movies = pd.read_parquet(PROC / "movies.parquet")
    chosen = selectMovies(movies, MIN_LIKES)
    movieIds = chosen.movieId.values.astype(np.int32)
    n = len(movieIds)
    chosen["node"] = np.arange(n)
    chosen.to_parquet(PROC / "nodes.parquet", index=False)
    noYear = int(((movies.n_likes >= MIN_LIKES) & movies.year.isna()).sum())
    coverage = chosen.n_ratings.sum() / movies.n_ratings.sum()
    print(f"filmes na projeção: {n} (>= {MIN_LIKES} likes, tau={TAU_MAIN}; {noYear} sem ano "
          f"excluídos); cobrem {coverage:.1%} das avaliações")

    # rede ingênua: aresta se C[i, j] >= k
    gridRows = []
    for tau in TAU_GRID:
        coLikes, nUsers, nLikes, userDegree = cooccurrence(ratings, movieIds, tau)
        popularity = np.diag(coLikes).astype(float)
        print(f"tau={tau}: {nUsers:,} usuários, {nLikes:,} likes ({time.time() - start:.0f}s)")
        if tau == TAU_MAIN:
            mainCo, mainUsers, mainUserDeg, mainLikes = coLikes, nUsers, userDegree, nLikes
        for k in K_GRID:
            adj = (coLikes >= k).astype(np.float32)
            np.fill_diagonal(adj, 0)
            metrics = graphMetrics(adj, popularity)
            metrics.update({"tau": tau, "k_min": k, "users": nUsers})
            gridRows.append(metrics)
            print(f"  k={k:>5}: E={metrics['E']:>10,} rho={metrics['spearman_degree_popularity']:.3f} "
                  f"Q={metrics['modularity']:.3f} ({time.time() - start:.0f}s)")
            del adj
        if tau != TAU_MAIN:
            del coLikes
    pd.DataFrame(gridRows).to_csv(TAB / "sensibilidade_projecao_ingenua.csv", index=False)

    # backbone BiCM
    likes = np.diag(mainCo).astype(np.int64)
    popularity = likes.astype(float)
    edges, bicmInfo = bicmBackbone(mainCo, mainUserDeg)
    edges.to_parquet(PROC / "edges_backbone.parquet", index=False)
    nEdges = len(edges)
    print(f"backbone BiCM: {bicmInfo} ({time.time() - start:.0f}s)")

    # hipergeométrico
    hyperI, hyperJ, hyperCo, hyperExpected, hyperLogP = hypergeomTest(mainCo, mainUsers)
    hyperKeep, hyperThreshold = significantMask(hyperLogP, n)
    hyperInfo = {"n_pairs_tested": int(len(hyperCo)), "n_edges": int(hyperKeep.sum()), **hyperThreshold,
                 "median_lift": float(np.median(hyperCo[hyperKeep] / hyperExpected[hyperKeep]))}
    validation = validateHypergeomBound(mainCo, mainUsers)
    print(f"hipergeométrico: {hyperInfo}; validação do limite: {validation} ({time.time() - start:.0f}s)")

    # redes de comparação com o mesmo número de arestas
    iu, ju = np.triu_indices(n, 1)
    allCo = mainCo[iu, ju].astype(np.float64)
    likesI, likesJ = likes[iu].astype(np.float64), likes[ju].astype(np.float64)
    networks = {"BiCM": (edges.i.values, edges.j.values)}
    networks["contagem bruta"] = topPairs(allCo, iu, ju, nEdges)
    networks["Jaccard"] = topPairs(allCo / (likesI + likesJ - allCo), iu, ju, nEdges)
    networks["cosseno"] = topPairs(allCo / np.sqrt(likesI * likesJ), iu, ju, nEdges)
    networks["hipergeométrico"] = topPairs(-hyperLogP, hyperI, hyperJ, nEdges)
    networks["hipergeométrico (Bonferroni)"] = (hyperI[hyperKeep], hyperJ[hyperKeep])
    del allCo, likesI, likesJ
    ni, nj = networks["contagem bruta"]
    naive = pd.DataFrame({"i": ni, "j": nj, "co_likes": mainCo[ni, nj]})
    naive.to_parquet(PROC / "edges_naive_sameE.parquet", index=False)
    bicmInfo["naive_sameE_min_co_likes"] = int(naive.co_likes.min())

    comparison = {}
    for name, (src, dst) in networks.items():
        comparison[name] = graphMetrics(adjacency(n, src, dst), popularity)
        print(f"{name}: E={comparison[name]['E']:,} rho={comparison[name]['spearman_degree_popularity']:.3f} "
              f"Q={comparison[name]['modularity']:.3f} ({time.time() - start:.0f}s)")
    pd.DataFrame(comparison).to_csv(TAB / "comparacao_redes.csv")

    meta = {"n_movies": int(n), "min_likes": MIN_LIKES, "tau": TAU_MAIN,
            "items_without_year_excluded": noYear,
            "users_with_like": int(mainUsers), "likes_in_projection": int(mainLikes),
            "max_likes_one_user_in_projection": int(mainUserDeg.max()),
            "coverage_ratings": float(coverage),
            "movies_rated_excluded": int((movies.n_ratings > 0).sum() - n),
            "backbone_bicm": bicmInfo, "backbone_hypergeom": hyperInfo,
            "hypergeom_bound_validation": validation}
    with open(RESULTS / "projection_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"ok ({time.time() - start:.0f}s)")


if __name__ == "__main__":
    main()
