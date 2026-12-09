"""Louvain repetido, partição de consenso e medidas de estabilidade."""
import random

import igraph as ig
import numpy as np


def louvain(graph, seed, weights=None):
    ig.set_random_number_generator(random.Random(seed))
    return np.array(graph.community_multilevel(weights=weights).membership)


def relabelBySize(membership):
    """Renumera as comunidades por tamanho (0 = a maior)."""
    membership = np.asarray(membership)
    order = np.argsort(-np.bincount(membership), kind="stable")
    newLabel = np.empty_like(order)
    newLabel[order] = np.arange(len(order))
    return newLabel[membership]


def nmi(a, b):
    return ig.compare_communities(list(a), list(b), method="nmi")


def runMany(graph, runs, firstSeed, weights=None):
    partitions = [louvain(graph, firstSeed + r, weights) for r in range(runs)]
    modularities = np.array([graph.modularity(p, weights=weights) for p in partitions])
    return partitions, modularities


def countBig(membership, minSize):
    return int((np.bincount(membership) >= minSize).sum())


def coassignment(src, dst, partitions):
    """Fração das execuções em que as duas pontas de cada aresta ficam juntas."""
    stacked = np.vstack(partitions)
    return (stacked[:, src] == stacked[:, dst]).mean(0)


def consensus(graph, partitions, firstSeed, runs=20, threshold=0.5, maxIter=10, weights=None):
    """Consenso de Lancichinetti e Fortunato (2012), só sobre as arestas do grafo.

    Cada vértice sempre mantém a sua aresta mais forte, para não ficar isolado.
    """
    edgeList = np.array(graph.get_edgelist(), dtype=np.int64)
    src, dst = edgeList[:, 0], edgeList[:, 1]
    endpoint = np.concatenate([src, dst])
    edgeIndex = np.concatenate([np.arange(len(src))] * 2)
    info = {"converged": False}
    for it in range(maxIter):
        together = coassignment(src, dst, partitions)
        keep = together >= threshold
        # aresta mais forte de cada vértice
        order = np.lexsort((-np.concatenate([together, together]), endpoint))
        isFirst = np.r_[True, endpoint[order][1:] != endpoint[order][:-1]]
        keep[edgeIndex[order][isFirst]] = True

        reduced = ig.Graph(n=graph.vcount(), edges=edgeList[keep].tolist())
        edgeWeights = together[keep]
        if weights is not None:
            edgeWeights = edgeWeights * np.asarray(weights)[keep]
        partitions = [louvain(reduced, firstSeed + 1000 * (it + 1) + r, weights=edgeWeights)
                      for r in range(runs)]
        agreement = min(nmi(partitions[0], p) for p in partitions[1:])
        info = {"iterations": it + 1, "converged": bool(agreement > 1 - 1e-9),
                "min_nmi_last_round": float(agreement), "frac_edges_kept": float(keep.mean())}
        if info["converged"]:
            break
    return relabelBySize(partitions[0]), info


def recovery(reference, partitions, minSize):
    """Melhor Jaccard de cada comunidade da referência em cada execução.

    Retorna {comunidade: (Jaccard médio, fração com Jaccard >= 0,5, Jaccard mínimo)}.
    """
    reference = np.asarray(reference)
    sizes = np.bincount(reference)
    bigOnes = [c for c in range(len(sizes)) if sizes[c] >= minSize]
    best = {c: [] for c in bigOnes}
    for p in partitions:
        p = np.asarray(p)
        partSizes = np.bincount(p)
        for c in bigOnes:
            overlap = np.bincount(p[reference == c], minlength=len(partSizes))
            jaccard = overlap / (sizes[c] + partSizes - overlap)
            best[c].append(jaccard.max())
    result = {}
    for c in bigOnes:
        values = np.array(best[c])
        result[c] = (float(values.mean()), float((values >= 0.5).mean()), float(values.min()))
    return result


def stabilitySummary(graph, partitions, modularities, reference, minSize):
    nBig = np.array([countBig(p, minSize) for p in partitions])
    pairNmi = [nmi(partitions[a], partitions[b])
               for a in range(len(partitions)) for b in range(a + 1, len(partitions))]
    nmiToRef = [nmi(p, reference) for p in partitions]
    counts = zip(*np.unique(nBig, return_counts=True))
    return {
        "runs": len(partitions),
        "modularity_min": float(modularities.min()),
        "modularity_mean": float(modularities.mean()),
        "modularity_max": float(modularities.max()),
        "n_communities_distribution": {int(k): int(v) for k, v in counts},
        "nmi_between_runs_mean": float(np.mean(pairNmi)),
        "nmi_between_runs_min": float(np.min(pairNmi)),
        "nmi_runs_vs_consensus_mean": float(np.mean(nmiToRef)),
        "nmi_runs_vs_consensus_min": float(np.min(nmiToRef)),
        "modularity_consensus": float(graph.modularity(reference)),
    }
