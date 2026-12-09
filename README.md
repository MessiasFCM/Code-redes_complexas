# Tp-redes-complexas

Análise topológica de co-preferência de filmes no MovieLens 25M: viés de popularidade,
comunidades e "filmes-ponte". Trabalho de Redes Complexas (UFSJ, 2026.2), Lucas Eduardo
Bernardes de Paula e Messias Feres Curi Melo.

- Relatório de análise, com todos os resultados e a interpretação: [ANALISE.md](ANALISE.md)

## Como reproduzir

Requisitos: Python 3.13 (testado com 3.13.14 no Windows 11), cerca de 8 GB de RAM livre
(a variante `MIN_LIKES=50` da robustez é a etapa mais pesada) e ~3 GB de disco para
`data/`.

```bash
python -m venv .venv && .venv/Scripts/activate   # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cd src
python download_data.py   # baixa ~250 MB do GroupLens e confere o MD5
python run_all.py         # roda todas as etapas (tempo de cada uma em results/run_manifest.json)
```

> **Atenção:** `run_all.py` sobrescreve `results/`.
> Para regenerar só as figuras: `python run_all.py --only make_figures`.
> Para recomeçar de uma etapa: `python run_all.py --from s03`.

| Etapa | Script | O que faz |
|---|---|---|
| 1 | `s01_preprocess.py` | lê as 25 M de avaliações, os metadados e o Tag Genome; estatísticas da rede bipartida |
| 2 | `s02_projection.py` | projeção filme-filme (C = BᵀB), grade da projeção ingênua (τ, k), backbone BiCM com Bonferroni e linhas de base com o mesmo nº de arestas (contagem, Jaccard, cosseno, hipergeométrico) |
| 3 | `s03_analysis.py` | métricas descritivas e modelo nulo; Louvain repetido + partição de consenso + Leiden; estabilidade; partições alternativas; centralidades; betweenness controlada por grau; participação; filmes-ponte; subcomunidades |
| 4 | `s04_spreading.py` | cascata independente com controle pareado por grau; passeios aleatórios |
| 5 | `s05_robustness.py` | robustez das comunidades a 7 variantes (ponderada, FDR, τ, corte de likes, janela temporal) |
| 6 | `make_figures.py` | figuras em PNG (perfil `artigo` em `results/figures/`; perfil `slides` em `results/figures/slides/`) |

`communities.py` (consenso e estabilidade), `names.py` (nomes das comunidades, presos a
filmes-âncora), `plotstyle.py` (estilo dos gráficos) e `config.py` (todos os parâmetros e
sementes) são módulos auxiliares.

Saídas em `results/`: tabelas CSV (`results/tables/`), JSONs de métricas, figuras PNG e
`run_manifest.json` (parâmetros, versões e tempos). Os dados brutos e
intermediários (`data/`) não são versionados.

Dados: F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context*.
ACM TiiS 5, 4, Article 19. https://doi.org/10.1145/2827872
