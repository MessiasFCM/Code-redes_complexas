"""Gera as figuras a partir de results/.

artigo: results/figures/*.png
slides: results/figures/slides/*.png
Uso: python make_figures.py [artigo|slides]   (sem argumento, gera os dois)
"""
import json
import sys

import numpy as np
import pandas as pd
from adjustText import adjust_text
from matplotlib.collections import LineCollection
from matplotlib.ticker import MaxNLocator

import plotstyle as ps
from config import FIG, MIN_COMM, RESULTS, TAB, TAU_MAIN
from names import communityLabel, communityNames, subcommunityLabel, subcommunityNames

CSV_FILES = {
    "ratings": "fig_notas", "ccdf": "fig_ccdf_avaliacoes", "lorenz": "fig_lorenz",
    "naiveGrid": "sensibilidade_projecao_ingenua", "nodes": "nos_metricas",
    "condMedian": "fig_betweenness_mediana_condicional", "deciles": "popularidade_decis",
    "bridges": "pontes_participacao", "commProfile": "comunidades_perfil",
    "subProfile": "subcomunidades_perfil", "genreBase": "generos_base",
    "layoutEdges": "fig_rede_arestas", "cascadeCurves": "fig_cascata_curvas",
    "cascadeDiffs": "espalhamento_cascata_diferencas", "walkCurves": "fig_passeio_curvas",
    "walks": "espalhamento_passeio", "robustness": "robustez_resumo",
}


def readJson(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def loadData():
    data = {"bipartite": readJson("bipartite_stats.json"), "network": readJson("network_metrics.json"),
            "spreading": readJson("spreading_meta.json")}
    for key, name in CSV_FILES.items():
        if (TAB / f"{name}.csv").exists():
            data[key] = pd.read_csv(TAB / f"{name}.csv")
    data["comparison"] = pd.read_csv(TAB / "comparacao_redes.csv", index_col=0)
    data["commGenres"] = pd.read_csv(TAB / "comunidades_generos_contagem.csv", index_col=0)
    data["subGenres"] = pd.read_csv(TAB / "subcomunidades_generos_contagem.csv", index_col=0)
    data["obsExp"] = pd.read_csv(TAB / "comunidades_obs_esp_configuracao.csv", index_col=0)
    data["relDensity"] = pd.read_csv(TAB / "comunidades_densidade_relativa.csv", index_col=0)
    data["names"] = communityNames(data["nodes"])
    data["subNames"] = subcommunityNames(data["nodes"])
    data["bigComms"] = sorted(data["commProfile"].community.astype(int).tolist())
    return data


def annotateHeatmap(ax, matrix, fmt, useWhite):
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            ax.text(j, i, fmt(value), ha="center", va="center", fontsize=ps.style["small"] - 0.5,
                    color="white" if abs(useWhite(value)) else ps.INK)


def longTailFigure(data):
    fig, ax = ps.newFigure(1, 3)
    ratings = data["ratings"]
    ax[0].bar(ratings.nota, ratings.n / 1e6, width=0.36,
              color=[ps.CAT[0] if v >= TAU_MAIN else ps.OTHER for v in ratings.nota])
    ax[0].set_xlabel("nota")
    ax[0].set_ylabel("avaliações (milhões)")
    ax[0].set_xticks([1, 2, 3, 4, 5])
    top = (ratings.n / 1e6).max()
    ax[0].set_ylim(0, top * 1.18)
    ax[0].annotate("", xy=(TAU_MAIN - 0.2, top * 1.08), xytext=(5.2, top * 1.08),
                   arrowprops=dict(arrowstyle="-", color=ps.CAT[0], lw=1))
    ax[0].text((TAU_MAIN + 5) / 2, top * 1.10, "likes", ha="center", va="bottom",
               fontsize=ps.style["small"], color=ps.CAT[0])
    ps.panel(ax[0], "a", "notas")

    ccdf = data["ccdf"]
    for serie, label, color, marker in [("filme", "por filme", ps.CAT[0], "o"),
                                        ("usuario", "por usuário", ps.INK, "s")]:
        s = ccdf[ccdf.serie == serie]
        ax[1].loglog(s.k, s.ccdf, color=color, label=label, marker=marker, markevery=0.12,
                     mec="white", mew=0.5)
    ax[1].set_xlabel("nº de avaliações, k")
    ax[1].set_ylabel("P(X ≥ k)")
    ax[1].legend(loc="lower left")
    ps.panel(ax[1], "b", "cauda longa")

    lorenz, bip = data["lorenz"], data["bipartite"]
    ax[2].plot(lorenz.frac_filmes, lorenz.frac_avaliacoes, color=ps.CAT[0])
    ax[2].plot([0, 1], [0, 1], color=ps.OTHER, ls="--", lw=0.8)
    for frac, share in [(0.01, bip["share_top1pct_movies"]), (0.10, bip["share_top10pct_movies"])]:
        ax[2].plot(frac, share, "o", color=ps.INK, ms=ps.style["ms"])
        ax[2].annotate(f"{ps.pct(frac)} dos filmes:\n{ps.pct(share)} das avaliações", (frac, share),
                       xytext=(10, -14) if frac > 0.05 else (12, -30), textcoords="offset points",
                       fontsize=ps.style["small"], color=ps.INK)
    ax[2].set_xlabel("fração dos filmes")
    ax[2].set_ylabel("fração das avaliações")
    ax[2].set_xlim(0, 1)
    ax[2].set_ylim(0, 1.01)
    ps.panel(ax[2], "c", f"concentração (Gini {ps.num(bip['gini_ratings_per_movie'])})")
    fig.tight_layout(w_pad=1.2)
    return fig


def naiveProjectionFigure(data):
    fig, ax = ps.newFigure(1, 3)
    grid, comp = data["naiveGrid"], data["comparison"]
    for i, tau in enumerate(sorted(grid.tau.unique())):
        d = grid[grid.tau == tau].sort_values("k_min")
        lineStyle = dict(color=ps.SEQ[2 + 2 * i], marker=ps.MARKERS[i], label=f"τ = {ps.num(tau, 1)}",
                         mec="white", mew=0.5)
        ax[0].loglog(d.k_min, d.density, **lineStyle)
        ax[1].semilogx(d.k_min, d.spearman_degree_popularity, **lineStyle)
        ax[2].semilogx(d.k_min, d.modularity, **lineStyle)
    for a, metric in zip(ax, ["density", "spearman_degree_popularity", "modularity"]):
        a.axhline(comp.loc[metric, "BiCM"], color=ps.INK, ls="--", lw=0.9, label="backbone BiCM (τ = 4)")
        a.set_xlabel("mínimo de usuários em comum, k")
    ax[0].set_ylabel("densidade")
    ax[1].set_ylabel("ρ de Spearman (grau, likes)")
    ax[2].set_ylabel("modularidade (Louvain)")
    ax[1].set_ylim(0, 1.02)
    ax[0].legend(loc="upper right")
    ps.panel(ax[0], "a", "densidade")
    ps.panel(ax[1], "b", "grau × popularidade")
    ps.panel(ax[2], "c", "estrutura de comunidades")
    fig.tight_layout(w_pad=1.2)
    return fig


def degreeFigure(data):
    fig, ax = ps.newFigure(1, 3)
    nodes, net = data["nodes"], data["network"]
    bins = np.arange(0, max(nodes.degree.max(), nodes.degree_naive.max()) + 50, 50)
    for col, label, color, ls in [("degree", "backbone BiCM", ps.CAT[0], "-"),
                                  ("degree_naive", "ingênua (mesmo E)", ps.INK, "--")]:
        ax[0].hist(nodes[col], bins=bins, density=True, histtype="step", color=color, ls=ls,
                   lw=ps.style["lw"], label=label)
    ax[0].set_yscale("log")
    ax[0].set_xlabel("grau")
    ax[0].set_ylabel("densidade de probabilidade")
    ax[0].legend()
    ax[0].text(0.97, 0.62, f"isolados: {net['isolated']} (BiCM)\n{net['naive_isolated']} (ingênua)",
               transform=ax[0].transAxes, ha="right", fontsize=ps.style["small"], color=ps.INK2)
    ps.panel(ax[0], "a", "distribuição de graus")

    for a, col, label, color, rho, letter in [
            (ax[1], "degree", "backbone BiCM", ps.CAT[0], net["spearman_degree_likes_backbone"], "b"),
            (ax[2], "degree_naive", "rede ingênua", ps.INK, net["spearman_degree_likes_naive"], "c")]:
        hasEdges = nodes[col] > 0
        a.scatter(nodes.n_likes[hasEdges], nodes[col][hasEdges], s=2, color=color, alpha=0.25, lw=0,
                  rasterized=True)
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_xlabel("likes do filme")
        a.set_ylabel("grau")
        a.text(0.96, 0.05, f"ρ = {ps.num(rho)}", transform=a.transAxes, ha="right",
               fontsize=ps.style["font"], color=ps.INK)
        ps.panel(a, letter, label)
    ax[2].set_ylim(ax[1].get_ylim()[0], None)
    fig.tight_layout(w_pad=1.2)
    return fig


def stabilityFigure(data):
    fig, ax = ps.newFigure(1, 3)
    comms = data["network"]["communities"]
    louvainQ = np.array(comms["modularity_runs"])
    leidenQ = np.array(comms["leiden"]["modularity_runs"])
    lo = min(louvainQ.min(), leidenQ.min())
    hi = max(louvainQ.max(), leidenQ.max(), comms["modularity_consensus"])
    bins = np.linspace(lo - 0.0005, hi + 0.0005, 18)
    ax[0].hist(louvainQ, bins=bins, color=ps.CAT[0], alpha=0.85, label=f"Louvain ({len(louvainQ)} execuções)")
    ax[0].hist(leidenQ, bins=bins, histtype="step", color=ps.INK, lw=ps.style["lw"],
               label=f"Leiden ({len(leidenQ)})")
    ax[0].axvline(comms["modularity_consensus"], color=ps.CAT[1], ls="--", lw=ps.style["lw"], label="consenso")
    ax[0].set_xlabel("modularidade Q")
    ax[0].set_ylabel("execuções")
    ax[0].yaxis.set_major_locator(MaxNLocator(integer=True))
    ax[0].set_ylim(0, ax[0].get_ylim()[1] * 1.45)
    ax[0].legend(loc="upper left")
    ps.panel(ax[0], "a", "modularidade")

    howMany = {int(k): v for k, v in comms["n_communities_distribution"].items()}
    ks = np.arange(min(howMany), max(howMany) + 1)
    ax[1].bar(ks, [howMany.get(k, 0) for k in ks], color=ps.CAT[0], width=0.6)
    ax[1].set_xticks(ks)
    ax[1].set_xlabel(f"comunidades com ≥ {MIN_COMM} filmes")
    ax[1].set_ylabel("execuções do Louvain")
    ps.panel(ax[1], "b", "nº de comunidades")

    big = data["bigComms"]
    recovery = comms["recovery"]
    jaccard = [recovery[f"C{c}"]["mean_best_jaccard"] for c in big]
    recovered = [recovery[f"C{c}"]["frac_runs_recovered"] for c in big]
    ax[2].bar(range(len(big)), jaccard, color=[ps.communityColor(c) for c in big], width=0.6)
    for i, (jac, frac) in enumerate(zip(jaccard, recovered)):
        ax[2].text(i, jac + 0.02, ps.pct(frac), ha="center", fontsize=ps.style["small"], color=ps.INK)
    ax[2].set_xticks(range(len(big)), [communityLabel(c, data["names"], short=True) for c in big])
    ax[2].set_ylim(0, 1.12)
    ax[2].set_ylabel("Jaccard médio\n(melhor correspondência)")
    ps.panel(ax[2], "c", "recuperação por comunidade")
    fig.tight_layout(w_pad=1.2)
    return fig


def networkFigure(data):
    fig, ax = ps.newFigure(1, 1, height=ps.style["width"] * 0.62)
    nodes, edges = data["nodes"], data["layoutEdges"]
    hasEdges = nodes.degree > 0   # o filme isolado não entra no desenho
    x = np.where(hasEdges, nodes.x, np.nan)
    y = np.where(hasEdges, nodes.y, np.nan)
    segments = np.stack([np.c_[x[edges.i], y[edges.i]], np.c_[x[edges.j], y[edges.j]]], axis=1)
    ax.add_collection(LineCollection(segments, colors=ps.OTHER, linewidths=0.12, alpha=0.18,
                                     rasterized=True))
    community = nodes.community.values
    big = set(data["bigComms"])
    colors = np.array([ps.communityColor(c) if c in big else ps.OTHER for c in community])
    sizes = 0.6 + 6 * np.sqrt(nodes.degree.values / nodes.degree.max())
    order = np.argsort(nodes.degree.values)   # os de grau alto por cima
    ax.scatter(x[order], y[order], s=sizes[order], c=colors[order], lw=0, alpha=0.85, rasterized=True)
    handles = []
    for c in data["bigComms"]:
        inC = community == c
        handles.append(ax.scatter([], [], s=25, color=ps.communityColor(c),
                                  label=f"{communityLabel(c, data['names'])} ({inC.sum()} filmes)"))
        ax.text(np.nanmedian(x[inC]), np.nanmedian(y[inC]), f"C{c}", fontsize=ps.style["font"] + 1,
                weight="bold", ha="center", va="center", color=ps.INK,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=ps.communityColor(c), lw=0.8, alpha=0.9))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, markerscale=1)
    ax.set_aspect("equal")
    ax.autoscale()
    ax.set_axis_off()
    fig.tight_layout()
    return fig


def genreLift(counts, genreBase, minGenre=30):
    """log2 do lift de cada gênero em cada grupo (com pseudo-contagem)."""
    base = genreBase.set_index("genero")
    genres = [g for g in base.index if base.loc[g, "n_filmes"] >= minGenre and g in counts.columns]
    nTotal = base.n_total.iloc[0]
    share = (counts[genres].values + 0.5) / (counts.n_filmes.values[:, None] + 1.0)
    return np.log2(share / (base.loc[genres, "n_filmes"].values / nTotal)), genres


def genreFigure(data):
    commLift, genres = genreLift(data["commGenres"], data["genreBase"])
    subLift, subGenres = genreLift(data["subGenres"], data["genreBase"])
    subLift = subLift[:, [subGenres.index(g) for g in genres]]
    order = np.lexsort((-commLift.max(0), commLift.argmax(0)))
    commLift, subLift, genres = commLift[:, order], subLift[:, order], [genres[i] for i in order]

    height = ps.style["width"] * (0.16 + 0.028 * (len(commLift) + len(subLift)))
    fig, ax = ps.newFigure(2, 1, height=height, sharex=True,
                           gridspec_kw={"height_ratios": [len(commLift), len(subLift)]})
    limit = 2.5
    commRows = [communityLabel(c, data["names"]) for c in data["bigComms"]]
    subRows = [subcommunityLabel(s, data["subNames"]) for s in data["subProfile"].subcommunity]
    for a, matrix, rows, letter, title in [(ax[0], commLift, commRows, "a", "comunidades"),
                                           (ax[1], subLift, subRows, "b", "subcomunidades")]:
        image = a.imshow(np.clip(matrix, -limit, limit), cmap=ps.divergingCmap().reversed(),
                         vmin=-limit, vmax=limit, aspect="auto", interpolation="nearest")
        a.set_yticks(range(len(rows)), rows)
        a.grid(False)
        ps.panel(a, letter, title)
    annotateHeatmap(ax[0], commLift, lambda v: ps.num(2 ** v, 1), lambda v: abs(v) > 1.6)
    ax[1].set_xticks(range(len(genres)), genres, rotation=55, ha="right")
    colorbar = fig.colorbar(image, ax=ax, shrink=0.6, pad=0.01)
    colorbar.set_label("lift do gênero (escala log₂)")
    ticks = [-2, -1, 0, 1, 2]
    colorbar.set_ticks(ticks, labels=[ps.num(2.0 ** t, 2 if t < -1 else 1).replace(",0", "") for t in ticks])
    return fig


def eraFigure(data):
    fig, ax = ps.newFigure(1, 2, height=ps.style["width"] * 0.40)
    subs = data["subProfile"]
    for c in data["bigComms"]:
        d = subs[subs.community == c]
        ax[0].scatter(d.median_year, d.mean_rating, s=8 + d.n_movies / 4, color=ps.communityColor(c),
                      alpha=0.8, ec="white", lw=0.5, label=communityLabel(c, data["names"]))
    labels = [ax[0].text(r.median_year, r.mean_rating, r.subcommunity, fontsize=ps.style["small"] - 1,
                         color=ps.INK) for r in subs.itertuples()]
    adjust_text(labels, ax=ax[0], expand_axes=False, ensure_inside_axes=True)
    ax[0].set_xlabel("ano mediano de lançamento")
    ax[0].set_ylabel("nota média dos filmes")
    handles, legendLabels = ax[0].get_legend_handles_labels()
    ps.panel(ax[0], "a", "subcomunidades (área ∝ nº de filmes)")

    nodes = data["nodes"]
    for c in data["bigComms"]:
        d = nodes[nodes.community == c]
        ax[1].scatter(d.year, d.like_year_median, s=2, color=ps.communityColor(c), alpha=0.35, lw=0,
                      rasterized=True)
    ax[1].set_xlabel("ano de lançamento")
    ax[1].set_ylabel("ano mediano dos likes")
    ax[1].text(0.04, 0.93, f"ρ = {ps.num(data['network']['spearman_release_year_vs_like_year'])}",
               transform=ax[1].transAxes, color=ps.INK)
    ps.panel(ax[1], "b", "lançamento × época dos likes")
    fig.tight_layout(w_pad=1.5, rect=(0, 0.13, 1, 1))
    legend = fig.legend(handles, legendLabels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    for handle in legend.legend_handles:
        handle.set_sizes([30])
    return fig


def betweenCommunitiesFigure(data):
    fig, ax = ps.newFigure(1, 2, height=ps.style["width"] * 0.42)
    labels = [communityLabel(c, data["names"], short=True) for c in data["bigComms"]]
    limit = 3.0
    for a, matrix, letter, title in [(ax[0], data["obsExp"].values, "a", "observado / esperado (configuração)"),
                                     (ax[1], data["relDensity"].values, "b", "densidade relativa à global")]:
        image = a.imshow(np.clip(np.log2(matrix), -limit, limit), cmap=ps.divergingCmap().reversed(),
                         vmin=-limit, vmax=limit)
        annotateHeatmap(a, matrix, lambda v: ps.num(v, 2), lambda v: abs(np.log2(v)) > 0.65 * limit)
        a.set_xticks(range(len(labels)), labels)
        a.set_yticks(range(len(labels)), labels)
        a.grid(False)
        colorbar = fig.colorbar(image, ax=a, shrink=0.8)
        ticks = np.arange(-int(limit), int(limit) + 1)
        colorbar.set_ticks(ticks, labels=[ps.num(2.0 ** t, 2).rstrip("0").rstrip(",") for t in ticks])
        ps.panel(a, letter, title)
    fig.tight_layout(w_pad=2)
    return fig


def medianBand(ax, x, median, q1, q3, color, label, marker, ls="-"):
    ax.fill_between(x, q1, q3, color=color, alpha=0.15, lw=0)
    ax.plot(x, median, color=color, marker=marker, ls=ls, label=label, mec="white", mew=0.5)


def centralityFigure(data):
    fig, ax = ps.newFigure(2, 2, height=ps.style["width"] * 0.74)
    ax = ax.ravel()
    nodes, condMedian = data["nodes"], data["condMedian"]
    hasEdges = nodes.degree > 0
    ax[0].scatter(nodes.degree[hasEdges], nodes.betweenness[hasEdges] + 1, s=2, color=ps.CAT[0],
                  alpha=0.2, lw=0, rasterized=True)
    ax[0].plot(10 ** condMedian.log10_grau, 10 ** condMedian.mediana_log10_betw, color=ps.INK,
               label="mediana condicional")
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("grau no backbone")
    ax[0].set_ylabel("betweenness + 1")
    ax[0].legend(loc="upper left")
    ax[0].text(0.97, 0.06, f"ρ = {ps.num(data['network']['centrality']['spearman_betweenness_degree'])}",
               transform=ax[0].transAxes, ha="right", color=ps.INK)
    ps.panel(ax[0], "a", "betweenness × grau")

    decile = np.arange(1, 11)
    for col, label, color, marker, ls in [("degree", "backbone BiCM", ps.CAT[0], "o", "-"),
                                          ("degree_naive", "ingênua (mesmo E)", ps.INK, "s", "--")]:
        byDecile = nodes.groupby("decil_likes")[col]
        medianBand(ax[1], decile, byDecile.median(), byDecile.quantile(0.25), byDecile.quantile(0.75),
                   color, label, marker, ls)
    ax[1].set_yscale("log")
    ax[1].set_xlabel("decil de popularidade (likes)")
    ax[1].set_ylabel("grau (mediana e IQR)")
    ax[1].set_xticks(decile)
    ax[1].legend(loc="upper left")
    ps.panel(ax[1], "b", "grau por decil de popularidade")

    deciles = data["deciles"]
    medianBand(ax[2], decile, deciles.resid_mediano, deciles.resid_q1, deciles.resid_q3, ps.CAT[0],
               "resíduo", "o")
    ax[2].axhline(0, color=ps.INK2, lw=0.8)
    ax[2].set_xlabel("decil de popularidade (likes)")
    ax[2].set_ylabel("resíduo de log₁₀ betweenness")
    ax[2].set_xticks(decile)
    ps.panel(ax[2], "c", "betweenness controlada por grau")

    for c in sorted(data["bigComms"]):
        d = nodes[(nodes.community == c) & hasEdges]
        ax[3].scatter(d.degree, d.participation, s=2, color=ps.communityColor(c), alpha=0.3, lw=0,
                      rasterized=True)
    ax[3].set_xscale("log")
    ax[3].axvline(100, color=ps.INK2, ls=":", lw=0.8)
    bridges = data["bridges"].head(12)
    marked = nodes.set_index("title").loc[bridges.title]
    ax[3].scatter(marked.degree, marked.participation, s=16, facecolor="none", ec=ps.INK, lw=0.8,
                  label=f"{len(bridges)} filmes-ponte da tabela")
    ax[3].set_xlim(nodes.degree[hasEdges].min() * 0.8, nodes.degree.max() * 1.25)
    ax[3].set_ylim(-0.02, 0.9)
    ax[3].legend(loc="lower left")
    ax[3].set_xlabel("grau no backbone")
    ax[3].set_ylabel("coeficiente de participação")
    ps.panel(ax[3], "d", "participação (cor = comunidade)")
    fig.tight_layout(h_pad=1.2, w_pad=1.5)
    return fig


def spreadingFigure(data):
    fig, ax = ps.newFigure(2, 2, height=ps.style["width"] * 0.78)
    ax = ax.ravel()

    # (a) curvas da cascata
    curves = data["cascadeCurves"]
    mults = sorted(curves.p_mult_pc.unique())
    shown = 2.0 if 2.0 in mults else mults[len(mults) // 2]
    for name, (color, marker, ls) in ps.STRATEGY_STYLE.items():
        d = curves[(curves.p_mult_pc == shown) & (curves.estrategia == name) & (curves.grupo == "estratégia")]
        if len(d):
            ax[0].plot(d.passo, d.comunidades_media, color=color, marker=marker, ls=ls, markevery=4,
                       label=name, mec="white", mew=0.4)
            below = name == "betweenness alta e pouco populares"   # rótulo abaixo para não colidir
            ax[0].text(d.passo.max() - 0.5, d.comunidades_media.iloc[-1] + (-0.06 if below else 0.04), name,
                       ha="right", va="top" if below else "bottom", fontsize=ps.style["small"] - 1,
                       color=ps.INK)
    ax[0].set_xlim(0, curves.passo.max())
    ax[0].set_ylim(0, len(data["bigComms"]) + 0.15)
    ax[0].set_xlabel("passo da cascata")
    ax[0].set_ylabel("comunidades alcançadas (média)")
    ps.panel(ax[0], "a", f"cascata, p = {ps.num(shown, 0)}·p$_c$")

    # (b) diferença contra o controle de mesmo grau
    diffs = data["cascadeDiffs"]
    names = [n for n in ps.STRATEGY_STYLE if n in set(diffs.estrategia)]
    for k, mult in enumerate(mults):
        d = diffs[diffs.p_mult_pc == mult].set_index("estrategia").loc[names]
        yPos = np.arange(len(names)) + (k - (len(mults) - 1) / 2) * 0.22
        ax[1].errorbar(d.dif_comunidades, yPos, xerr=1.96 * d.dif_comunidades_ep, fmt=ps.MARKERS[k],
                       color=ps.SEQ[2 + 2 * k], ms=ps.style["ms"], lw=0.9, capsize=0,
                       label=f"p = {ps.num(mult, 0)}·p$_c$")
    ax[1].axvline(0, color=ps.INK2, lw=0.8)
    yLabels = [n.replace(" e ", "\ne ") for n in names]
    ax[1].set_yticks(range(len(names)), yLabels)
    ax[1].invert_yaxis()
    ax[1].set_xlabel("Δ comunidades: estratégia − controle de grau")
    ax[1].legend(loc="lower left", fontsize=ps.style["small"] - 1)
    ps.panel(ax[1], "b", "cascata: efeito além do grau (IC 95%)")

    # (c) passeio a partir das sementes
    walks = data["walks"]
    walks = walks[walks.estrategia.notna()].set_index(["estrategia", "grupo"])
    dotSize = ps.style["ms"] ** 2 * 2.2
    for k, name in enumerate(names):
        strategy = walks.loc[(name, "estratégia")].comunidades_distintas_10_passos
        control = walks.loc[(name, "controle por grau")].comunidades_distintas_10_passos
        ax[2].plot([control, strategy], [k, k], color=ps.OTHER, lw=1.2, zorder=1)
        ax[2].scatter(control, k, s=dotSize, facecolor="white", ec=ps.INK, lw=0.9, zorder=2,
                      label="controle de grau" if k == 0 else None)
        ax[2].scatter(strategy, k, s=dotSize, color=ps.INK, zorder=3, label="estratégia" if k == 0 else None)
    randomSeeds = walks.loc[("aleatória", "estratégia")].comunidades_distintas_10_passos
    ax[2].axvline(randomSeeds, color=ps.INK2, ls=":", lw=0.9, label="sementes aleatórias")
    ax[2].set_yticks(range(len(names)), yLabels)
    ax[2].invert_yaxis()
    ax[2].set_xlabel("comunidades distintas visitadas em 10 passos")
    left = ax[2].get_xlim()[0]
    ax[2].set_xlim(left, left + (walks.comunidades_distintas_10_passos.max() - left) * 1.55)
    ax[2].legend(loc="upper right", bbox_to_anchor=(1.0, 0.86), fontsize=ps.style["small"] - 1)
    ps.panel(ax[2], "c", "passeio: a partir das sementes")

    # (d) permanência na comunidade de origem
    stay = data["walkCurves"]
    for c in data["bigComms"]:
        d = stay[stay.community == c]
        ax[3].plot(d.passo, d.prob, color=ps.communityColor(c), marker=ps.MARKERS[c % 8],
                   ms=ps.style["ms"] - 0.5, mec="white", mew=0.4,
                   label=communityLabel(c, data["names"], short=True))
        ax[3].axhline(d.prob_estacionaria.iloc[0], color=ps.communityColor(c), ls=":", lw=0.9)
    ax[3].set_ylim(0, 1.02)
    ax[3].set_xlabel("recomendações seguidas")
    ax[3].set_ylabel("P(ainda na comunidade de origem)")
    ax[3].legend(loc="upper right", fontsize=ps.style["small"] - 1, ncol=2)
    ps.panel(ax[3], "d", "passeio: permanência (⋯ equilíbrio)")
    fig.tight_layout(h_pad=1.2, w_pad=1.0)
    return fig


VARIANT_LABEL = {"ponderada": "ponderada", "FDR": "FDR", "tau=3.5": r"$\tau$ = 3,5",
                 "tau=4.5": r"$\tau$ = 4,5", "MIN_LIKES=50": "≥ 50 likes", "MIN_LIKES=200": "≥ 200 likes",
                 "janela 2014-2019": "janela 2014–2019"}


def robustnessFigure(data):
    fig, ax = ps.newFigure(1, 2, height=ps.style["width"] * 0.36, gridspec_kw={"width_ratios": [1, 1.25]})
    rob = data["robustness"].copy()
    rob["variante"] = rob.variante.map(lambda v: VARIANT_LABEL.get(v, v))
    y = np.arange(len(rob))
    ax[0].barh(y, rob.nmi_vs_main, color=ps.CAT[0], height=0.6)
    ax[0].axvline(rob.piso_ruido_nmi.iloc[0], color=ps.INK, ls="--", lw=0.9, label="piso de ruído")
    ax[0].set_yticks(y, rob.variante)
    ax[0].invert_yaxis()
    ax[0].set_xlim(0, 1)
    ax[0].set_xlabel("NMI com a partição principal")
    ax[0].legend(loc="lower right")
    ps.panel(ax[0], "a", "concordância global")

    jaccardCols = [c for c in rob.columns if c.startswith("jaccard_C")]
    matrix = rob[jaccardCols].values
    image = ax[1].imshow(matrix, cmap=ps.sequentialCmap(), vmin=0, vmax=1, aspect="auto")
    annotateHeatmap(ax[1], matrix, lambda v: ps.num(v, 2), lambda v: v > 0.6)
    ax[1].set_xticks(range(len(jaccardCols)), [c.replace("jaccard_", "") for c in jaccardCols])
    ax[1].set_yticks(y, rob.variante)
    ax[1].grid(False)
    fig.colorbar(image, ax=ax[1], shrink=0.85, label="melhor Jaccard")
    ps.panel(ax[1], "b", "recuperação de cada comunidade")
    fig.tight_layout(w_pad=1.5)
    return fig


# nome do arquivo de saída -> função que desenha a figura
FIGURES = {
    "f01_cauda_longa": longTailFigure,
    "f02_projecao_ingenua": naiveProjectionFigure,
    "f03_graus": degreeFigure,
    "f04_estabilidade": stabilityFigure,
    "f05_rede": networkFigure,
    "f06_generos": genreFigure,
    "f07_epocas": eraFigure,
    "f08_entre_comunidades": betweenCommunitiesFigure,
    "f09_centralidade": centralityFigure,
    "f10_espalhamento": spreadingFigure,
    "f11_robustez": robustnessFigure,
}


def main():
    profiles = sys.argv[1:] or ["artigo", "slides"]
    data = loadData()
    skipped = []
    for profile in profiles:
        ps.apply(profile)
        outDir = FIG if profile == "artigo" else FIG / "slides"
        outDir.mkdir(parents=True, exist_ok=True)
        for fileName, makeFigure in FIGURES.items():
            try:
                figure = makeFigure(data)
            except KeyError as err:   # falta o resultado de alguma etapa
                skipped.append(fileName)
                print(f"{profile}: {fileName} PULADA (faltam dados: {err})")
                continue
            ps.save(figure, outDir / f"{fileName}.png")
            print(f"{profile}: {fileName}")
    if skipped:
        sys.exit(f"figuras não geradas: {sorted(set(skipped))}")


if __name__ == "__main__":
    main()
