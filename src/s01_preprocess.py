"""Etapa 1: lê o MovieLens 25M e grava avaliações, filmes e Tag Genome em data/processed."""
import json
import time

import numpy as np
import pandas as pd

from config import PROC, RAW, RESULTS, TAB, TAU_GRID, TAU_MAIN, ensureDirs


def gini(values):
    values = np.sort(np.asarray(values, dtype=float))
    n = len(values)
    cum = np.cumsum(values)
    return (n + 1 - 2 * (cum / cum[-1]).sum()) / n


def ccdfPoints(values, maxPoints=600):
    """Pontos (k, P(X >= k)), reamostrados em escala log."""
    values = np.sort(np.asarray(values))
    prob = 1 - np.arange(len(values)) / len(values)
    ks, first = np.unique(values, return_index=True)
    pk = prob[first]
    if len(ks) > maxPoints:
        keep = np.unique(np.geomspace(1, len(ks), maxPoints).astype(int) - 1)
        ks, pk = ks[keep], pk[keep]
    return ks, pk


def loadRatings():
    ratings = pd.read_csv(RAW / "ratings.csv",
                          dtype={"userId": "int32", "movieId": "int32", "rating": "float32",
                                 "timestamp": "int64"})
    ratings["ryear"] = pd.to_datetime(ratings.pop("timestamp"), unit="s").dt.year.astype("int16")
    return ratings


def loadMovies(ratings):
    movies = pd.read_csv(RAW / "movies.csv")
    year = movies["title"].str.extract(r"\((\d{4})\)\s*$")[0]
    movies["year"] = pd.to_numeric(year, errors="coerce").astype("Int64")
    movies["genres"] = movies["genres"].apply(
        lambda g: [] if g == "(no genres listed)" else g.split("|"))

    byMovie = ratings.groupby("movieId")["rating"]
    stats = pd.DataFrame({"n_ratings": byMovie.size(), "mean_rating": byMovie.mean()})
    likes = ratings[ratings.rating >= TAU_MAIN]
    stats["n_likes"] = likes.groupby("movieId").size()
    stats["n_likes"] = stats["n_likes"].fillna(0).astype(int)
    stats["like_year_median"] = likes.groupby("movieId")["ryear"].median()
    movies = movies.merge(stats, left_on="movieId", right_index=True, how="left")
    movies[["n_ratings", "n_likes"]] = movies[["n_ratings", "n_likes"]].fillna(0).astype(int)
    return movies, likes


def saveGenome():
    scores = pd.read_csv(RAW / "genome-scores.csv",
                         dtype={"movieId": "int32", "tagId": "int16", "relevance": "float32"})
    tags = pd.read_csv(RAW / "genome-tags.csv")
    movieIds = np.sort(scores.movieId.unique())
    tagIds = np.sort(scores.tagId.unique())
    relevance = np.zeros((len(movieIds), len(tagIds)), dtype=np.float32)
    rows = np.searchsorted(movieIds, scores.movieId.values)
    cols = np.searchsorted(tagIds, scores.tagId.values)
    relevance[rows, cols] = scores.relevance.values
    tagNames = tags.set_index("tagId").loc[tagIds, "tag"].values.astype(str)
    np.savez_compressed(PROC / "genome.npz", movieIds=movieIds, tags=tagNames, M=relevance)
    print(f"genome: {relevance.shape}")
    return len(movieIds)


def main():
    start = time.time()
    ensureDirs()
    ratings = loadRatings()
    ratings.to_parquet(PROC / "ratings.parquet", index=False)
    print(f"ratings: {len(ratings):,} linhas ({time.time() - start:.0f}s)")

    movies, likes = loadMovies(ratings)
    movies.to_parquet(PROC / "movies.parquet", index=False)
    nGenome = saveGenome()

    # rede bipartida usuário-filme
    nUsers = ratings.userId.nunique()
    rated = movies[movies.n_ratings > 0]
    perUser = ratings.groupby("userId").size()
    perMovie = np.sort(rated.n_ratings.values)[::-1]
    cumShare = np.cumsum(perMovie) / perMovie.sum()
    nMovies = len(perMovie)
    stats = {
        "n_ratings": int(len(ratings)), "n_users": int(nUsers),
        "n_movies_catalog": int(len(movies)), "n_movies_rated": int(nMovies),
        "density_bipartite": len(ratings) / (nUsers * nMovies),
        "mean_rating": float(ratings.rating.mean()),
        "frac_positive_ratings": float(len(likes) / len(ratings)),
        "n_positive_ratings": int(len(likes)),
        "ratings_per_user_median": float(perUser.median()),
        "ratings_per_user_mean": float(perUser.mean()),
        "ratings_per_user_max": int(perUser.max()),
        "ratings_per_movie_median": float(np.median(perMovie)),
        "ratings_per_movie_mean": float(perMovie.mean()),
        "movies_with_lt_10_ratings": float((perMovie < 10).mean()),
        "share_top1pct_movies": float(cumShare[int(0.01 * nMovies) - 1]),
        "share_top10pct_movies": float(cumShare[int(0.10 * nMovies) - 1]),
        "gini_ratings_per_movie": float(gini(perMovie)),
        "gini_ratings_per_user": float(gini(perUser.values)),
        "movies_with_genome": int(nGenome),
        "rated_items_without_year": int(rated.year.isna().sum()),
        "rating_year_min": int(ratings.ryear.min()), "rating_year_max": int(ratings.ryear.max()),
    }
    for tau in TAU_GRID:
        likesPerMovie = ratings[ratings.rating >= tau].groupby("movieId").size()
        stats[f"n_movies_with_100_likes_tau{tau}"] = int((likesPerMovie >= 100).sum())
    with open(RESULTS / "bipartite_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(json.dumps(stats, indent=2))

    # dados da figura de cauda longa
    hist = ratings.rating.value_counts().sort_index()
    pd.DataFrame({"nota": hist.index, "n": hist.values}).to_csv(TAB / "fig_notas.csv", index=False)
    rows = []
    for serie, values in [("filme", perMovie), ("usuario", perUser.values)]:
        ks, pk = ccdfPoints(values)
        rows += [{"serie": serie, "k": int(k), "ccdf": float(p)} for k, p in zip(ks, pk)]
    pd.DataFrame(rows).to_csv(TAB / "fig_ccdf_avaliacoes.csv", index=False)

    points = np.unique(np.r_[np.linspace(0, nMovies - 1, 800).astype(int),
                             int(0.01 * nMovies) - 1, int(0.10 * nMovies) - 1])
    lorenz = pd.DataFrame({"frac_filmes": (points + 1) / nMovies, "frac_avaliacoes": cumShare[points]})
    lorenz.to_csv(TAB / "fig_lorenz.csv", index=False)

    top20 = rated.sort_values("n_ratings", ascending=False)[["title", "n_ratings", "n_likes", "mean_rating"]]
    top20.head(20).to_csv(TAB / "top20_populares.csv", index=False)
    print(f"ok ({time.time() - start:.0f}s)")


if __name__ == "__main__":
    main()
