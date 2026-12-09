"""Etapa 3: métricas descritivas, comunidades, centralidade e filmes-ponte do backbone."""
import json
import random
import time
from multiprocessing import Pool

import igraph as ig
import leidenalg
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import communities as cm
from config import (BRIDGE_MIN_DEGREE, CONSENSUS_MAX_ITER, CONSENSUS_RUNS, CONSENSUS_THRESHOLD,
                    DEGREE_BINS, ERA_SPLIT, KNN_LAYOUT, LEIDEN_RUNS, LOUVAIN_RUNS, MIN_COMM,
                    N_PROCS, PROC, RESULTS, SEED, SUB_RUNS, TAB, ensureDirs)


def loadNetworks():
    nodes = pd.read_parquet(PROC / "nodes.parquet")
    nodes["genres"] = nodes.genres.apply(list)
    edges = pd.read_parquet(PROC / "edges_backbone.parquet")
    naive = pd.read_parquet(PROC / "edges_naive_sameE.parquet")
    graph = ig.Graph(n=len(nodes), edges=list(zip(edges.i.tolist(), edges.j.tolist())))
    naiveGraph = ig.Graph(n=len(nodes), edges=list(zip(naive.i.tolist(), naive.j.tolist())))
    return nodes, edges, graph, naiveGraph


def betweennessChunk(args):
    n, edgeList, weights, sources = args
    graph = ig.Graph(n=n, edges=edgeList)
    return np.array(graph.betweenness(sources=sources, directed=False, weights=weights))


def parallelBetweenness(graph, weights=None):
    """Betweenness exata: divide as fontes entre processos e soma os resultados."""
    edgeList = graph.get_edgelist()
    weights = None if weights is None else list(map(float, weights))
    chunks = [list(map(int, c)) for c in np.array_split(np.arange(graph.vcount()), N_PROCS * 3)]
    with Pool(N_PROCS) as pool:
        parts = pool.map(betweennessChunk, [(graph.vcount(), edgeList, weights, c) for c in chunks])
    return np.sum(parts, axis=0)


def participation(adjList, membership):
    """Coeficiente de participação: 1 - soma_s (k_is / k_i)^2."""
    coef = np.zeros(len(adjList))
    interFrac = np.full(len(adjList), np.nan)
    for v, neighbors in enumerate(adjList):
        if neighbors:
            perComm = np.bincount(membership[neighbors])
            coef[v] = 1 - ((perComm / len(neighbors)) ** 2).sum()
            ownComm = membership[v]
            interFrac[v] = 1 - perComm[ownComm] / len(neighbors) if ownComm < len(perComm) else 1.0
    return coef, interFrac


def averagePathSample(graph, nSources, seed):
    giant = graph.connected_components().giant()
    rng = np.random.default_rng(seed)
    sources = rng.choice(giant.vcount(), size=min(nSources, giant.vcount()), replace=False)
    dist = np.array(giant.distances(source=sources.tolist()), dtype=float)
    dist = dist[np.isfinite(dist) & (dist > 0)]
    return float(dist.mean()), int(dist.max()), giant.vcount()


def genrePartition(nodes):
    """Cada filme vai para o seu gênero mais raro."""
    freq = pd.Series([g for genres in nodes.genres for g in genres]).value_counts()
    labels = [min(genres, key=lambda g: freq[g]) if len(genres) else "(nenhum)" for genres in nodes.genres]
    return pd.factorize(pd.Series(labels))[0], freq


def conditionalMedianResidual(x, y, bins):
    """Resíduo de y em relação à mediana de y em cada faixa de x."""
    ok = np.isfinite(x) & np.isfinite(y)
    edges = np.unique(np.quantile(x[ok], np.linspace(0, 1, bins + 1)))
    binOf = np.clip(np.searchsorted(edges, x[ok], side="right") - 1, 0, len(edges) - 2)
    used = [b for b in range(len(edges) - 1) if (binOf == b).any()]
    centerX = np.array([np.median(x[ok][binOf == b]) for b in used])
    centerY = np.array([np.median(y[ok][binOf == b]) for b in used])
    residual = np.full(len(x), np.nan)
    residual[ok] = y[ok] - np.interp(x[ok], centerX, centerY)
    return residual, centerX, centerY


def describe(graph, naiveGraph, nodes):
    n, nEdges = graph.vcount(), graph.ecount()
    degree = np.array(graph.degree())
    pathLen, diameter, giantSize = averagePathSample(graph, 600, SEED)
    naivePathLen, _, _ = averagePathSample(naiveGraph, 600, SEED)

    # modelo nulo: reconexão que preserva os graus (3 realizações)
    nulls = []
    for r in range(3):
        ig.set_random_number_generator(random.Random(SEED + r))
        rewired = graph.copy()
        rewired.rewire(n=5 * nEdges)
        nulls.append((rewired.transitivity_avglocal_undirected(mode="zero"),
                      rewired.transitivity_undirected(),
                      averagePathSample(rewired, 300, SEED + r)[0]))
        del rewired
    nulls = np.array(nulls)

    metrics = {
        "N": n, "E": nEdges, "density": 2 * nEdges / (n * (n - 1)), "mean_degree": 2 * nEdges / n,
        "median_degree": float(np.median(degree)), "max_degree": int(degree.max()),
        "max_over_mean_degree": float(degree.max() / degree.mean()),
        "cv_degree": float(degree.std() / degree.mean()),
        "isolated": int((degree == 0).sum()), "n_components": len(graph.connected_components()),
        "giant_N": giantSize, "giant_frac": giantSize / n,
        "clustering_zero": graph.transitivity_avglocal_undirected(mode="zero"),
        "transitivity": graph.transitivity_undirected(),
        "assortativity_degree": graph.assortativity_degree(directed=False),
        "avg_path_length_est": pathLen, "diameter_lower_bound": diameter,
        "er_clustering": 2 * nEdges / (n * (n - 1)), "er_path_length": np.log(n) / np.log(2 * nEdges / n),
        "rewired_clustering_zero_mean": float(nulls[:, 0].mean()),
        "rewired_clustering_zero_sd": float(nulls[:, 0].std()),
        "rewired_transitivity_mean": float(nulls[:, 1].mean()),
        "rewired_path_length_mean": float(nulls[:, 2].mean()),
        "rewired_realizations": 3,
        "naive_clustering_zero": naiveGraph.transitivity_avglocal_undirected(mode="zero"),
        "naive_assortativity_degree": naiveGraph.assortativity_degree(directed=False),
        "naive_avg_path_length_est": naivePathLen,
        "naive_isolated": int((np.array(naiveGraph.degree()) == 0).sum()),
        "spearman_degree_likes_backbone": spearmanr(degree, nodes.n_likes).statistic,
        "spearman_degree_likes_naive": spearmanr(naiveGraph.degree(), nodes.n_likes).statistic,
    }
    clusteringRatio = metrics["clustering_zero"] / metrics["rewired_clustering_zero_mean"]
    pathRatio = pathLen / metrics["rewired_path_length_mean"]
    metrics["small_world_sigma"] = clusteringRatio / pathRatio
    return metrics


def detectCommunities(graph):
    """Louvain repetido, consenso, piso de ruído e Leiden como conferência."""
    partitions, modularities = cm.runMany(graph, LOUVAIN_RUNS, SEED)
    membership, consensusInfo = cm.consensus(graph, partitions, SEED, CONSENSUS_RUNS,
                                             CONSENSUS_THRESHOLD, CONSENSUS_MAX_ITER)
    stats = cm.stabilitySummary(graph, partitions, modularities, membership, MIN_COMM)
    stats["consensus"] = consensusInfo
    stats["modularity_runs"] = modularities.tolist()
    stats["n_big_runs"] = [cm.countBig(p, MIN_COMM) for p in partitions]

    # piso de ruído: outro consenso, com outras sementes
    otherParts, _ = cm.runMany(graph, LOUVAIN_RUNS, SEED + 10_000)
    otherMemb, _ = cm.consensus(graph, otherParts, SEED + 10_000, CONSENSUS_RUNS,
                                CONSENSUS_THRESHOLD, CONSENSUS_MAX_ITER)
    stats["nmi_consensus_vs_independent_consensus"] = cm.nmi(membership, otherMemb)

    stats["recovery"] = {f"C{c}": {"mean_best_jaccard": v[0], "frac_runs_recovered": v[1],
                                   "min_best_jaccard": v[2]}
                         for c, v in cm.recovery(membership, partitions, MIN_COMM).items()}

    leidenQ, leidenParts = [], []
    for r in range(LEIDEN_RUNS):
        part = leidenalg.find_partition(graph, leidenalg.ModularityVertexPartition, seed=SEED + r)
        leidenQ.append(graph.modularity(part.membership))
        leidenParts.append(np.array(part.membership))
    bestLeiden = leidenParts[int(np.argmax(leidenQ))]
    stats["leiden"] = {"runs": LEIDEN_RUNS, "modularity_runs": [float(q) for q in leidenQ],
                       "modularity_max": float(max(leidenQ)),
                       "modularity_mean": float(np.mean(leidenQ)),
                       "n_communities_ge_min_best": cm.countBig(bestLeiden, MIN_COMM),
                       "nmi_best_vs_consensus": cm.nmi(bestLeiden, membership),
                       "nmi_runs_vs_consensus_mean": float(np.mean([cm.nmi(p, membership)
                                                                    for p in leidenParts]))}
    return membership, stats, partitions


def alternativePartitions(graph, nodes, membership):
    """Modularidade de partições feitas com metadados (época, nota, gênero)."""
    year = nodes.year.astype(float).values
    era = (year >= ERA_SPLIT).astype(int)
    prestige = (nodes.mean_rating.values >= np.median(nodes.mean_rating.values)).astype(int)
    rarestGenre, _ = genrePartition(nodes)
    firstGenre = pd.factorize(pd.Series([g[0] if g else "(nenhum)" for g in nodes.genres]))[0]
    rng = np.random.default_rng(SEED)
    shuffled = rng.permutation(membership)
    rows = []
    for name, part in [("Louvain (consenso)", membership),
                       (f"época (antes/depois de {ERA_SPLIT})", era),
                       ("época × prestígio", era * 2 + prestige),
                       ("prestígio (nota ≥ mediana)", prestige),
                       ("gênero mais específico", rarestGenre),
                       ("primeiro gênero listado", firstGenre),
                       ("aleatória (tamanhos do consenso)", shuffled)]:
        rows.append({"particao": name, "n_grupos": int(len(np.unique(part))),
                     "modularidade": graph.modularity(list(part)),
                     "nmi_com_consenso": cm.nmi(part, membership)})
    return pd.DataFrame(rows)


def betweenCommunities(edges, membership, degree, bigComms):
    """Densidade relativa à global e razão observado/esperado (modelo de configuração)."""
    sizes = np.bincount(membership)
    degreeSum = np.bincount(membership, weights=degree)
    twoE = degree.sum()
    density = len(edges) / (len(membership) * (len(membership) - 1) / 2)
    commI, commJ = membership[edges.i.values], membership[edges.j.values]
    k = len(bigComms)
    relDensity, obsExp = np.zeros((k, k)), np.zeros((k, k))
    for ia, a in enumerate(bigComms):
        for ib, b in enumerate(bigComms):
            nEdges = np.sum(((commI == a) & (commJ == b)) | ((commI == b) & (commJ == a)))
            pairs = sizes[a] * (sizes[a] - 1) / 2 if a == b else sizes[a] * sizes[b]
            relDensity[ia, ib] = (nEdges / pairs) / density
            expected = degreeSum[a] ** 2 / (2 * twoE) if a == b else degreeSum[a] * degreeSum[b] / twoE
            obsExp[ia, ib] = nEdges / expected
    labels = [f"C{c}" for c in bigComms]
    return (pd.DataFrame(relDensity, index=labels, columns=labels),
            pd.DataFrame(obsExp, index=labels, columns=labels))


def profileGroups(nodes, labels, groups, adjList, genome, tagMean, tagSd, tagNames, genreMatrix):
    """Tamanho, ano, nota, tags típicas e contagem de gêneros de cada grupo."""
    totalLikes = nodes.n_likes.values.sum()
    rows, genreCounts = [], []
    for group in groups:
        idx = np.where(labels == group)[0]
        sub = nodes.iloc[idx]
        tagZ = (np.nanmean(genome[idx], 0) - tagMean) / tagSd
        sameGroup = [labels[w] == group for v in idx for w in adjList[v]]
        byLikes = sub.sort_values("n_likes", ascending=False)
        rows.append({
            "grupo": group, "n_movies": len(idx), "share_likes": sub.n_likes.sum() / totalLikes,
            "median_year": float(sub.year.median()),
            "median_like_year": float(sub.like_year_median.median()),
            "mean_rating": float(sub.mean_rating.mean()), "median_likes": float(sub.n_likes.median()),
            "frac_internal_edges": float(np.mean(sameGroup)) if sameGroup else np.nan,
            "top_tags": ", ".join(tagNames[np.argsort(-tagZ)[:8]]),
            "top_movies": " | ".join(byLikes.title.head(6)),
            "top_movieIds": " ".join(map(str, byLikes.movieId.head(6))),
            "top_bridges": " | ".join(sub.sort_values("participation", ascending=False).title.head(4)),
        })
        genreCounts.append(genreMatrix[idx].sum(0))
    return pd.DataFrame(rows), np.array(genreCounts)


def detectSubcommunities(graph, membership, bigComms):
    """Mesmo procedimento (Louvain + consenso) dentro de cada comunidade."""
    sub = np.full(graph.vcount(), -1)
    stats, recoveryBySub = {}, {}
    for c in bigComms:
        idx = np.where(membership == c)[0]
        subgraph = graph.induced_subgraph(idx.tolist())
        seed = SEED + 100 * (c + 1)
        partitions, modularities = cm.runMany(subgraph, SUB_RUNS, seed)
        labels, consensusInfo = cm.consensus(subgraph, partitions, seed, CONSENSUS_RUNS,
                                             CONSENSUS_THRESHOLD, CONSENSUS_MAX_ITER)
        summary = cm.stabilitySummary(subgraph, partitions, modularities, labels, MIN_COMM)
        summary["consensus"] = consensusInfo
        stats[f"C{c}"] = summary
        for s, v in cm.recovery(labels, partitions, MIN_COMM).items():
            recoveryBySub[(c, s)] = v
        sub[idx] = labels
    return sub, stats, recoveryBySub


def networkLayout(n, edges):
    """Fruchterman-Reingold sobre o grafo dos vizinhos mais significativos de cada filme."""
    cols = ["i", "j", "neglog10_p", "ratio_obs_exp"]
    bothWays = pd.concat([edges[cols], edges[cols].rename(columns={"i": "j", "j": "i"})[cols]])
    ordered = bothWays.sort_values(["i", "neglog10_p", "ratio_obs_exp", "j"],
                                   ascending=[True, False, False, True])
    knn = ordered.groupby("i").head(KNN_LAYOUT)[["i", "j"]].to_numpy()
    knn = np.unique(np.sort(knn, 1), axis=0)
    knnGraph = ig.Graph(n=n, edges=knn.tolist())
    ig.set_random_number_generator(random.Random(SEED))
    coords = np.array(knnGraph.layout_fruchterman_reingold(niter=1500, grid=True).coords)
    rng = np.random.default_rng(SEED)
    edgeSample = knn[rng.choice(len(knn), size=min(25_000, len(knn)), replace=False)]
    return coords, edgeSample


def main():
    start = time.time()
    ensureDirs()
    nodes, edges, graph, naiveGraph = loadNetworks()
    n, nEdges = graph.vcount(), graph.ecount()
    degree = np.array(graph.degree())
    likes = nodes.n_likes.values
    adjList = graph.get_adjlist()
    print(f"backbone: N={n} E={nEdges} ({time.time() - start:.0f}s)")

    metrics = describe(graph, naiveGraph, nodes)
    print(f"descritiva ok ({time.time() - start:.0f}s)")

    # Comunidades
    membership, commStats, _ = detectCommunities(graph)
    sizes = np.bincount(membership)
    bigComms = [c for c in range(len(sizes)) if sizes[c] >= MIN_COMM]
    metrics["communities"] = commStats
    commStats["n_ge_min"] = len(bigComms)
    commStats["sizes"] = [int(sizes[c]) for c in bigComms]
    commStats["frac_nodes_in_ge_min"] = float(sizes[bigComms].sum() / n)
    intra = membership[edges.i.values] == membership[edges.j.values]
    metrics["frac_edges_intra_community"] = float(np.mean(intra))
    print(f"comunidades ok: {len(bigComms)} grandes, Q={graph.modularity(membership):.3f} "
          f"({time.time() - start:.0f}s)")

    alternativePartitions(graph, nodes, membership).to_csv(TAB / "particoes_alternativas.csv", index=False)
    relDensity, obsExp = betweenCommunities(edges, membership, degree, bigComms)
    relDensity.to_csv(TAB / "comunidades_densidade_relativa.csv")
    obsExp.to_csv(TAB / "comunidades_obs_esp_configuracao.csv")

    # fração de arestas entre filmes com algum gênero em comum
    genreSets = [set(g) for g in nodes.genres]

    def shareGenre(src, dst):
        return float(np.mean([bool(genreSets[a] & genreSets[b]) for a, b in zip(src, dst)]))

    rng = np.random.default_rng(SEED)
    randomPairs = rng.integers(0, n, (200_000, 2))
    randomPairs = randomPairs[randomPairs[:, 0] != randomPairs[:, 1]]
    naive = pd.read_parquet(PROC / "edges_naive_sameE.parquet")
    metrics["edges_sharing_genre"] = {
        "backbone": shareGenre(edges.i.values, edges.j.values),
        "naive_sameE": shareGenre(naive.i.values, naive.j.values),
        "random_pairs": shareGenre(randomPairs[:, 0], randomPairs[:, 1]),
        "backbone_intra_community": shareGenre(edges.i.values[intra], edges.j.values[intra]),
        "backbone_inter_community": shareGenre(edges.i.values[~intra], edges.j.values[~intra]),
    }

    # Centralidade
    betw = parallelBetweenness(graph)
    print(f"betweenness ok ({time.time() - start:.0f}s)")
    distance = 1.0 / edges.ratio_obs_exp.values.astype(float)  # aresta forte = curta
    betwWeighted = parallelBetweenness(graph, weights=distance)
    print(f"betweenness ponderada ok ({time.time() - start:.0f}s)")
    partCoef, interFrac = participation(adjList, membership)
    norm = (n - 1) * (n - 2) / 2
    nodes["degree"] = degree
    nodes["degree_naive"] = np.array(naiveGraph.degree())
    nodes["betweenness"] = betw
    nodes["betweenness_norm"] = betw / norm
    nodes["betweenness_w_norm"] = betwWeighted / norm
    nodes["pagerank"] = np.array(graph.pagerank())
    nodes["clustering"] = graph.transitivity_local_undirected(mode="zero")
    nodes["community"] = membership
    nodes["participation"] = partCoef
    nodes["inter_frac"] = interFrac

    # betweenness controlada pelo grau
    with np.errstate(divide="ignore"):
        logDegree = np.where(degree > 0, np.log10(np.maximum(degree, 1)), np.nan)
    residual, centerX, centerY = conditionalMedianResidual(logDegree, np.log10(betw + 1), DEGREE_BINS)
    nodes["betw_resid_deg"] = residual
    nodes["rank_likes"] = nodes.n_likes.rank(ascending=False, method="min").astype(int)
    nodes["rank_betweenness"] = nodes.betweenness.rank(ascending=False, method="min").astype(int)
    pd.DataFrame({"log10_grau": centerX, "mediana_log10_betw": centerY}).to_csv(
        TAB / "fig_betweenness_mediana_condicional.csv", index=False)

    connected = degree > 0
    top100Betw = set(nodes.nlargest(100, "betweenness").node)
    top100Weighted = set(nodes.nlargest(100, "betweenness_w_norm").node)
    top20Degree = nodes.nlargest(20, "degree")
    metrics["centrality"] = {
        "spearman_betweenness_likes": spearmanr(betw, likes).statistic,
        "spearman_betweenness_degree": spearmanr(betw, degree).statistic,
        "spearman_resid_deg_likes": spearmanr(residual[connected], likes[connected]).statistic,
        "spearman_participation_likes": spearmanr(partCoef[connected], likes[connected]).statistic,
        "spearman_participation_degree": spearmanr(partCoef[connected], degree[connected]).statistic,
        "spearman_betweenness_weighted_vs_unweighted": spearmanr(betwWeighted, betw).statistic,
        "overlap_top100_weighted_unweighted": len(top100Betw & top100Weighted),
        "betweenness_share_top1pct": float(np.sort(betw)[::-1][: n // 100].sum() / betw.sum()),
        "overlap_top30_betw_top30_likes": len(set(nodes.nlargest(30, "betweenness").node) &
                                              set(nodes.nlargest(30, "n_likes").node)),
        "overlap_top100_betw_top100_likes": len(top100Betw & set(nodes.nlargest(100, "n_likes").node)),
        "top20_degree_median_rank_likes": float(top20Degree.rank_likes.median()),
        "top20_degree_community_counts": {f"C{k}": int(v)
                                          for k, v in top20Degree.community.value_counts().items()},
        "rank_degree_of_most_popular": {r.title: int((degree > r.degree).sum() + 1)
                                        for r in nodes.nlargest(3, "n_likes").itertuples()},
    }

    # grau, betweenness e participação por decil de popularidade
    nodes["decil_likes"] = pd.qcut(nodes.n_likes.rank(method="first"), 10, labels=False)
    deciles = nodes.groupby("decil_likes").agg(
        likes_min=("n_likes", "min"), likes_max=("n_likes", "max"),
        grau_mediano=("degree", "median"), grau_q1=("degree", lambda s: s.quantile(0.25)),
        grau_q3=("degree", lambda s: s.quantile(0.75)),
        log10_betw_mediana=("betweenness", lambda s: np.median(np.log10(s + 1))),
        resid_mediano=("betw_resid_deg", "median"),
        resid_q1=("betw_resid_deg", lambda s: s.quantile(0.25)),
        resid_q3=("betw_resid_deg", lambda s: s.quantile(0.75)),
        participacao_mediana=("participation", "median")).reset_index()
    deciles.to_csv(TAB / "popularidade_decis.csv", index=False)
    print(f"centralidade ok ({time.time() - start:.0f}s)")

    # Perfis das comunidades (tags do Tag Genome e gêneros)
    genomeFile = np.load(PROC / "genome.npz", allow_pickle=True)
    genomeRow = pd.Series(np.arange(len(genomeFile["movieIds"])), index=genomeFile["movieIds"])
    hasGenome = nodes.movieId.isin(genomeRow.index).values
    genome = np.full((n, genomeFile["M"].shape[1]), np.nan, dtype=np.float32)
    genome[hasGenome] = genomeFile["M"][genomeRow.loc[nodes.movieId[hasGenome]].values]
    tagMean, tagSd = np.nanmean(genome, 0), np.nanstd(genome, 0) + 1e-6
    tagNames = genomeFile["tags"]
    _, genreFreq = genrePartition(nodes)
    allGenres = sorted(genreFreq.index)
    genreMatrix = np.array([[g in s for g in allGenres] for s in genreSets], dtype=float)
    pd.DataFrame({"genero": allGenres, "n_filmes": genreMatrix.sum(0).astype(int), "n_total": n}).to_csv(
        TAB / "generos_base.csv", index=False)

    commProfile, commGenres = profileGroups(nodes, membership, bigComms, adjList, genome, tagMean, tagSd,
                                            tagNames, genreMatrix)
    commProfile = commProfile.rename(columns={"grupo": "community"})
    for c in bigComms:
        rec = commStats["recovery"][f"C{c}"]
        commProfile.loc[commProfile.community == c, "recuperacao_jaccard_medio"] = rec["mean_best_jaccard"]
        commProfile.loc[commProfile.community == c, "recuperacao_frac_execucoes"] = rec["frac_runs_recovered"]
    commProfile.to_csv(TAB / "comunidades_perfil.csv", index=False)
    pd.DataFrame(commGenres.astype(int), columns=allGenres, index=[f"C{c}" for c in bigComms]).assign(
        n_filmes=commProfile.n_movies.values).to_csv(TAB / "comunidades_generos_contagem.csv")

    # Subcomunidades (chave = comunidade * 1000 + subcomunidade)
    sub, subStats, subRecovery = detectSubcommunities(graph, membership, bigComms)
    subKey = np.array([membership[v] * 1000 + sub[v] if sub[v] >= 0 else -1 for v in range(n)])
    subSizes = pd.Series(subKey).value_counts()
    subGroups = sorted(k for k, size in subSizes.items() if k >= 0 and size >= MIN_COMM)
    subProfile, subGenres = profileGroups(nodes, subKey, subGroups, adjList, genome, tagMean, tagSd,
                                          tagNames, genreMatrix)
    subProfile.insert(0, "subcommunity", [f"C{k // 1000}.{k % 1000}" for k in subProfile.grupo])
    subProfile.insert(1, "community", [k // 1000 for k in subProfile.grupo])
    subProfile["recuperacao_jaccard_medio"] = [subRecovery[(k // 1000, k % 1000)][0] for k in subProfile.grupo]
    subProfile["recuperacao_frac_execucoes"] = [subRecovery[(k // 1000, k % 1000)][1] for k in subProfile.grupo]
    subProfile = subProfile.drop(columns="grupo")
    subProfile.to_csv(TAB / "subcomunidades_perfil.csv", index=False)
    pd.DataFrame(subGenres.astype(int), columns=allGenres, index=subProfile.subcommunity).assign(
        n_filmes=subProfile.n_movies.values).to_csv(TAB / "subcomunidades_generos_contagem.csv")

    def subLabel(v):
        if degree[v] == 0:
            return "isolado"
        if membership[v] not in bigComms:
            return "resíduo"
        key = subKey[v]
        return f"C{key // 1000}.{key % 1000}" if key in subGroups else f"C{membership[v]}.resíduo"

    nodes["subcommunity"] = [subLabel(v) for v in range(n)]
    rarestGenre, _ = genrePartition(nodes)
    metrics["subcommunities"] = {"per_macro": subStats, "n_total_ge_min": len(subGroups),
                                 "frac_nodes_covered": float(subProfile.n_movies.sum() / n),
                                 "nmi_sub_vs_genre_partition": cm.nmi(pd.factorize(subKey)[0], rarestGenre)}
    print(f"subcomunidades ok: {len(subGroups)} ({time.time() - start:.0f}s)")

    # ano de lançamento x ano dos likes (efeito de coorte)
    releaseYear = nodes.year.astype(float).values
    likeYear = nodes.like_year_median.values
    both = np.isfinite(releaseYear) & np.isfinite(likeYear)
    metrics["spearman_release_year_vs_like_year"] = spearmanr(releaseYear[both], likeYear[both]).statistic

    # Filmes-ponte
    def neighborsByCommunity(v):
        neighbors = adjList[v]
        counts = pd.Series(membership[neighbors]).value_counts()
        return ", ".join(f"C{k} ({100 * cnt / len(neighbors):.0f}%)" for k, cnt in counts.head(3).items())

    cols = ["title", "year", "n_likes", "rank_likes", "degree", "betweenness_norm", "rank_betweenness",
            "betw_resid_deg", "participation", "inter_frac", "community"]
    topBetw = nodes.sort_values("betweenness", ascending=False).head(30).copy()
    topBetw["vizinhos_por_comunidade"] = [neighborsByCommunity(v) for v in topBetw.node]
    topBetw[cols + ["vizinhos_por_comunidade"]].to_csv(TAB / "top30_betweenness.csv", index=False)
    nodes.sort_values("n_likes", ascending=False)[cols].head(30).to_csv(
        TAB / "top30_populares_na_rede.csv", index=False)
    nodes.sort_values("degree_naive", ascending=False)[cols + ["degree_naive"]].head(30).to_csv(
        TAB / "top30_grau_rede_ingenua.csv", index=False)

    # ponte = grau >= BRIDGE_MIN_DEGREE, betweenness acima do esperado e participação alta
    candidates = nodes[(nodes.degree >= BRIDGE_MIN_DEGREE) & (nodes.betw_resid_deg > 0)]
    bridges = candidates.sort_values("participation", ascending=False).head(30).copy()
    bridges["vizinhos_por_comunidade"] = [neighborsByCommunity(v) for v in bridges.node]
    bridges[cols + ["vizinhos_por_comunidade"]].to_csv(TAB / "pontes_participacao.csv", index=False)
    metrics["bridges"] = {"n_candidates": int(len(candidates)),
                          "median_rank_likes_top30": float(bridges.rank_likes.median()),
                          "median_likes_top30": float(bridges.n_likes.median())}

    # melhores pontes para cada par de comunidades
    neighborCount = np.zeros((n, len(sizes)))
    for v, neighbors in enumerate(adjList):
        if neighbors:
            neighborCount[v] = np.bincount(membership[neighbors], minlength=len(sizes))
    pairRows = []
    for ia, a in enumerate(bigComms):
        for b in bigComms[ia + 1:]:
            fracA, fracB = neighborCount[:, a] / sizes[a], neighborCount[:, b] / sizes[b]
            score = np.minimum(fracA, fracB)
            for v in np.lexsort((np.arange(n), -score))[:6]:
                pairRows.append({"par": f"C{a}-C{b}", "title": nodes.title[v], "year": nodes.year[v],
                                 "community": membership[v], "n_likes": likes[v], "degree": degree[v],
                                 "frac_viz_em_A": fracA[v], "frac_viz_em_B": fracB[v], "score": score[v]})
    pd.DataFrame(pairRows).to_csv(TAB / "pontes_por_par.csv", index=False)

    # posições para a figura da rede
    coords, edgeSample = networkLayout(n, edges)
    nodes["x"], nodes["y"] = coords[:, 0], coords[:, 1]
    pd.DataFrame(edgeSample, columns=["i", "j"]).to_csv(TAB / "fig_rede_arestas.csv", index=False)

    out = nodes.copy()
    out["genres"] = out.genres.apply("|".join)
    out.to_csv(TAB / "nos_metricas.csv", index=False)
    nodes.to_parquet(PROC / "nodes_annotated.parquet", index=False)
    with open(RESULTS / "network_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False, default=float)
    print(f"ok ({time.time() - start:.0f}s)")


if __name__ == "__main__":
    main()
