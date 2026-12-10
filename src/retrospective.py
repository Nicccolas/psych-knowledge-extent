"""Exploratory, retrospective measures of how the field's embedding cloud changed over time
(decision log, 2026-12-09). None of them is the project's KE, and none is an input to the growth model.

KE is measured around each draw's own centroid, so it cannot show whether the field moved. The
functions here cover three questions:

- Location: how far each year's centroid sits from a fixed reference r (the centroid of a random
  half of the 2001-03 papers), with the sampling noise of both centroids removed; the exact
  identity mean||x - r||^2 = mean||x - c_t||^2 (spread) + ||c_t - r||^2 (drift); and a shift-share
  split of c_t - r by subfield.
- Distance distributions: quantiles of the distance to the draw's own centroid, and draws matched
  on abstract length.
- Structure: effective dimensionality, rotation of the main axes of variation, concentration and
  local density.

Every random choice uses numpy.random.default_rng([RETRO_SEED, PURPOSE[name], year, ...]). Fixed-size
samples throughout, including the nearest-neighbour reference sets.
"""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src import knowledge_extent as ke

RETRO_SEED = 20261209
PURPOSE = {"reference_split": 1, "centroid_samples": 2, "length_matched": 3}
# 4 (energy distance), 5 (new ground), 6 (temporal locality) and 7 (Leiden) were removed on 2026-12-10
REFERENCE_YEARS = (2001, 2002, 2003)
CENTROID_SAMPLE = 4_500        # papers per year for centroid measures (the 2001-03 measurement halves hold ~4,650)
N_METRIC_DRAWS = 100           # the first 100 of each year's annual KE draws
K = 10                         # nearest neighbours
DISTANCE_QUANTILES = (1, 5, 25, 50, 75, 95, 99)
N_PCS = 10
VARIANCE_SHARE = 0.8
LENGTH_BINS = 10
METRICS_VERSION = 2            # bump when draw_metrics changes, so a saved cache is not reused


def rng(purpose, *keys):
    return np.random.default_rng([RETRO_SEED, PURPOSE[purpose], *(int(key) for key in keys)])


# ---------------------------------------------------------------------------------------------
# Inputs

def load_field(embedding_dir, eligibility, years, replace=None):
    """All years' KE-eligible vectors stacked in year and pool order (float32), with a frame of
    openalex_id, publication_year and n_tokens (untruncated input tokens) row-aligned with them.
    Each year's block is exactly what ke.load_year returns, so the annual KE draws index into it."""
    eligible = eligibility.loc[eligibility["ke_eligible"]]
    blocks, frames = [], []
    for year in years:
        X, ids = ke.load_year(embedding_dir, year, set(eligible.loc[eligible["publication_year"] == year, "openalex_id"]),
                              replace)
        tokens = pd.read_parquet(Path(embedding_dir) / f"ids_{year}.parquet").set_index("openalex_id")["n_tokens"]
        blocks.append(X.astype(np.float32))
        frames.append(pd.DataFrame({"openalex_id": ids, "publication_year": int(year),
                                    "n_tokens": tokens.loc[ids].to_numpy()}))
    return np.concatenate(blocks), pd.concat(frames, ignore_index=True)


def reference_split(years_of_rows, years=REFERENCE_YEARS):
    """Boolean mask over the rows: True for a seeded random half of each reference year's papers.
    Their mean is the reference r; the other papers of those years are the measurement halves."""
    years_of_rows = np.asarray(years_of_rows)
    mask = np.zeros(len(years_of_rows), dtype=bool)
    for year in years:
        rows = np.flatnonzero(years_of_rows == year)
        mask[rng("reference_split", year).permutation(rows)[: len(rows) // 2]] = True
    return mask


def centroid_samples(years_of_rows, reference_mask, years, size=CENTROID_SAMPLE):
    """Per year, two disjoint random samples (A, B) of `size` rows outside the reference half. B is
    None when the year has fewer than 2 * size such rows (the 2001-03 measurement halves)."""
    years_of_rows = np.asarray(years_of_rows)
    samples = {}
    for year in years:
        rows = rng("centroid_samples", year).permutation(np.flatnonzero((years_of_rows == year) & ~reference_mask))
        if len(rows) < size:
            raise RuntimeError(f"{year}: only {len(rows)} papers for a centroid sample of {size}")
        samples[int(year)] = (np.sort(rows[:size]), np.sort(rows[size:2 * size]) if len(rows) >= 2 * size else None)
    return samples


def fingerprint(array):
    """SHA-256 of an array's float32 bytes."""
    return hashlib.sha256(np.ascontiguousarray(np.asarray(array, dtype=np.float32)).tobytes()).hexdigest()


# ---------------------------------------------------------------------------------------------
# Location

def centroid_noise(X):
    """Expected squared distance between the sample mean and the population mean: tr(Sigma) / n."""
    X = np.asarray(X, dtype=np.float64)
    return float(X.var(axis=0, ddof=1).sum() / len(X))


def centroid_drift(X, Y):
    """Distance between the means of two independent samples: raw, its expectation if the
    population means were equal, and the bias-corrected value sqrt(max(0, raw^2 - expectation^2))."""
    X, Y = np.asarray(X, dtype=np.float64), np.asarray(Y, dtype=np.float64)
    d2 = float(np.sum((X.mean(axis=0) - Y.mean(axis=0)) ** 2))
    e2 = centroid_noise(X) + centroid_noise(Y)
    return {"raw": np.sqrt(d2), "no_drift": np.sqrt(e2), "corrected": np.sqrt(max(d2 - e2, 0.0))}


def corrected_distances(means, noises):
    """Matrix of bias-corrected distances between centroids, from their means (rows) and noises."""
    means, noises = np.asarray(means, dtype=np.float64), np.asarray(noises, dtype=np.float64)
    sq = (means ** 2).sum(axis=1)
    d2 = sq[:, None] + sq[None, :] - 2 * means @ means.T
    corrected = np.sqrt(np.clip(d2 - noises[:, None] - noises[None, :], 0, None))
    np.fill_diagonal(corrected, 0.0)
    return corrected


def spread_drift(X, r):
    """mean||x - r||^2 = mean||x - c||^2 (spread) + ||c - r||^2 (drift), with c the mean of X."""
    X, r = np.asarray(X, dtype=np.float64), np.asarray(r, dtype=np.float64)
    c = X.mean(axis=0)
    return {"total": float(np.mean(np.sum((X - r) ** 2, axis=1))),
            "spread": float(np.mean(np.sum((X - c) ** 2, axis=1))),
            "drift": float(np.sum((c - r) ** 2))}


def shift_share(X, groups, R, reference_groups):
    """Split c - r (c the mean of X, r the mean of R) by group into
    mix = sum (w_s - w0_s) r_s (shares changed), within = sum w0_s (c_s - r_s) (group centroids moved),
    and interaction = sum (w_s - w0_s)(c_s - r_s). The three sum exactly to c - r.
    Returns the vectors and a per-group frame."""
    X, R = np.asarray(X, dtype=np.float64), np.asarray(R, dtype=np.float64)
    groups, reference_groups = np.asarray(groups), np.asarray(reference_groups)
    labels = sorted(set(groups) | set(reference_groups))
    missing = [g for g in labels if not ((groups == g).any() and (reference_groups == g).any())]
    if missing:
        raise RuntimeError(f"groups missing from one of the two sets: {missing}")
    rows, mix, within, interaction = [], 0.0, 0.0, 0.0
    for g in labels:
        w, w0 = np.mean(groups == g), np.mean(reference_groups == g)
        c_g, r_g = X[groups == g].mean(axis=0), R[reference_groups == g].mean(axis=0)
        mix = mix + (w - w0) * r_g
        within = within + w0 * (c_g - r_g)
        interaction = interaction + (w - w0) * (c_g - r_g)
        rows.append({"group": g, "share": w, "reference_share": w0, "papers": int((groups == g).sum()),
                     "reference_papers": int((reference_groups == g).sum()),
                     "within_vector": w0 * (c_g - r_g), "moved": float(np.linalg.norm(c_g - r_g))})
    total = X.mean(axis=0) - R.mean(axis=0)
    return {"total": total, "mix": mix, "within": within, "interaction": interaction}, pd.DataFrame(rows)


def projection_shares(components, total):
    """Each component's norm and its projection on the direction of `total` (projections sum to ||total||)."""
    unit = total / np.linalg.norm(total)
    return pd.DataFrame({name: {"norm": float(np.linalg.norm(v)), "projection": float(v @ unit)}
                         for name, v in components.items()}).T


# ---------------------------------------------------------------------------------------------
# Distances and neighbours

def squared_distances(X, Y=None):
    """Matrix of squared Euclidean distances between the rows of X and of Y (default X), from the Gram matrix."""
    X = np.asarray(X, dtype=np.float64)
    Y = X if Y is None else np.asarray(Y, dtype=np.float64)
    d2 = (X ** 2).sum(axis=1)[:, None] + (Y ** 2).sum(axis=1)[None, :] - 2 * X @ Y.T
    return np.clip(d2, 0, None)


def knn_from_squared(d2, k=K, exclude_self=True):
    """Indices and distances of each row's k nearest columns, nearest first."""
    d2 = np.array(d2, dtype=np.float64, copy=True)
    if exclude_self:
        np.fill_diagonal(d2, np.inf)
    idx = np.argpartition(d2, k, axis=1)[:, :k]
    part = np.take_along_axis(d2, idx, axis=1)
    order = np.argsort(part, axis=1)
    return np.take_along_axis(idx, order, axis=1), np.sqrt(np.take_along_axis(part, order, axis=1))


# ---------------------------------------------------------------------------------------------
# Structure

def covariance_eigenvalues(X):
    """Eigenvalues of the sample covariance, largest first, clipped at zero."""
    X = np.asarray(X, dtype=np.float64)
    centred = X - X.mean(axis=0)
    return np.clip(np.linalg.eigvalsh(centred.T @ centred / (len(X) - 1))[::-1], 0, None)


def participation_ratio(eigenvalues):
    """(sum lambda)^2 / sum lambda^2: the number of equally strong directions with the same spread."""
    eigenvalues = np.asarray(eigenvalues, dtype=np.float64)
    return float(eigenvalues.sum() ** 2 / (eigenvalues ** 2).sum())


def n_components_for(eigenvalues, share=VARIANCE_SHARE):
    """Number of leading principal components that hold `share` of the total variance."""
    cumulative = np.cumsum(eigenvalues) / np.sum(eigenvalues)
    return int(np.searchsorted(cumulative, share) + 1)


def top_components(X, k=N_PCS):
    """The k leading principal directions of X as orthonormal columns (d x k)."""
    X = np.asarray(X, dtype=np.float64)
    centred = X - X.mean(axis=0)
    _, vectors = np.linalg.eigh(centred.T @ centred)
    return vectors[:, ::-1][:, :k]


def subspace_overlap(U, V):
    """Mean squared cosine of the principal angles between two k-dimensional subspaces (1 = same, ~k/d = random)."""
    return float(np.sum((U.T @ V) ** 2) / U.shape[1])


def draw_metrics(S, r, tokens, k=K):
    """All per-draw measures for one fixed-size sample S (rows = papers). Returns a dict of scalars
    and the nearest-neighbour distance of each paper."""
    S = np.asarray(S, dtype=np.float64)
    n = len(S)
    c = S.mean(axis=0)
    distance = np.linalg.norm(S - c, axis=1)
    out = {f"dist_p{q}": float(v) for q, v in zip(DISTANCE_QUANTILES, np.percentile(distance, DISTANCE_QUANTILES))}
    out["dist_max"] = float(distance.max())
    out["dist_mean_sq"] = float(np.mean(distance ** 2))
    to_reference = np.linalg.norm(S - r, axis=1)
    out["ref_max"], out["ref_p95"] = float(to_reference.max()), float(np.percentile(to_reference, 95))

    d2 = squared_distances(S)
    norms = np.linalg.norm(S, axis=1)
    cosine = (S @ S.T) / np.outer(norms, norms)
    out["mean_cosine"] = float((cosine.sum() - np.trace(cosine)) / (n * (n - 1)))
    out["concentration"] = float(np.linalg.norm(c) / norms.mean())
    out["norm_mean"], out["norm_sd"] = float(norms.mean()), float(norms.std(ddof=1))

    eigenvalues = covariance_eigenvalues(S)
    out["participation_ratio"] = participation_ratio(eigenvalues)
    out["pcs_80"] = n_components_for(eigenvalues)

    _, neighbour_distance = knn_from_squared(d2, k)
    out["nn1_mean"], out[f"nn{k}_mean"] = float(neighbour_distance[:, 0].mean()), float(neighbour_distance[:, -1].mean())
    out["spearman_dist_tokens"] = float(stats.spearmanr(distance, tokens).statistic)
    return out, neighbour_distance[:, 0]


def year_metric_draws(X_year, year, r, tokens, n_draws=N_METRIC_DRAWS, size=ke.DRAW_SIZE):
    """draw_metrics for the first n_draws of the year's annual KE draws (the same papers KE uses:
    the draw stream is sequential, so its first n_draws rows are those of the 1,000-draw run)."""
    draws = ke.draw_indices(len(X_year), year, n_draws=n_draws, size=size)
    rows, nn1 = [], []
    for d, idx in enumerate(draws):
        metrics, nearest = draw_metrics(X_year[idx], r, tokens[idx])
        rows.append({"year": int(year), "draw": d, **metrics})
        nn1.append(nearest)
    return pd.DataFrame(rows), np.vstack(nn1)


def metric_draws(X, papers, r, years, output=None, n_draws=N_METRIC_DRAWS, size=ke.DRAW_SIZE):
    """year_metric_draws for every year, cached at `output` (parquet + .json, and the nearest-neighbour
    distances in a .npy) and reused only for the same vectors, papers, reference and settings.
    `papers` must be row-aligned with X and have publication_year, openalex_id and n_tokens."""
    config = {"version": METRICS_VERSION, "retro_seed": RETRO_SEED, "ke_seed": ke.SEED, "n_draws": n_draws,
              "draw_size": size, "k": K, "years": [int(min(years)), int(max(years))],
              "ids_sha256": ke.ids_fingerprint(papers["openalex_id"]), "vectors_sha256": fingerprint(X),
              "reference_sha256": fingerprint(r)}
    if output is not None:
        output = Path(output)
        meta, nn_path = output.with_suffix(".json"), output.with_suffix(".nn1.npy")
        if output.exists() and meta.exists() and nn_path.exists() and json.loads(meta.read_text())["config"] == config:
            return pd.read_parquet(output), np.load(nn_path)
    frames, nn1 = [], []
    year_of_row = papers["publication_year"].to_numpy()
    for year in years:
        rows = np.flatnonzero(year_of_row == year)
        block = papers.iloc[rows]
        frame, nearest = year_metric_draws(X[rows], year, r, block["n_tokens"].to_numpy(), n_draws, size)
        frames.append(frame)
        nn1.append(nearest)
    draws, nn1 = pd.concat(frames, ignore_index=True), np.vstack(nn1).astype(np.float32)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        draws.to_parquet(output, index=False)
        np.save(nn_path, nn1)
        meta.write_text(json.dumps({"created_at_utc": datetime.now(timezone.utc).isoformat(),
                                    "script": "src/retrospective.py", "config": config,
                                    "nn1": "nearest-neighbour distance of each paper, one row per draw, in draws order"},
                                   indent=2) + "\n")
    return draws, nn1


def extent_draws(X_year, year, r, n_draws=N_METRIC_DRAWS, size=ke.DRAW_SIZE):
    """Max and 95th percentile of the distance to the draw's own centroid and to r, for the first
    n_draws annual KE draws (cheap; used to repeat the extent with replaced vectors)."""
    rows = []
    for d, idx in enumerate(ke.draw_indices(len(X_year), year, n_draws=n_draws, size=size)):
        S = np.asarray(X_year[idx], dtype=np.float64)
        own, ref = np.linalg.norm(S - S.mean(axis=0), axis=1), np.linalg.norm(S - r, axis=1)
        rows.append({"year": int(year), "draw": d, "dist_max": own.max(), "dist_p95": np.percentile(own, 95),
                     "ref_max": ref.max(), "ref_p95": np.percentile(ref, 95)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# Length matching

def allocate(shares, size):
    """Integer counts proportional to `shares` that sum to `size` (largest remainder)."""
    shares = np.asarray(shares, dtype=np.float64) / np.sum(shares)
    counts = np.floor(shares * size).astype(int)
    counts[np.argsort(-(shares * size - counts))[: size - counts.sum()]] += 1
    return counts


def length_bins(reference_tokens, bins=LENGTH_BINS):
    """Inner bin edges (the reference deciles) and the reference's share in each bin (ties at an
    edge make the shares differ slightly from 1/bins)."""
    edges = np.percentile(reference_tokens, np.arange(1, bins) * 100 / bins)
    shares = np.bincount(np.digitize(reference_tokens, edges), minlength=bins) / len(reference_tokens)
    return edges, shares


def length_matched_indices(tokens, edges, counts, year, n_draws=N_METRIC_DRAWS):
    """n_draws samples of sum(counts) distinct rows whose token-count bins hold exactly `counts`."""
    bins = np.digitize(tokens, edges)
    pools = [np.flatnonzero(bins == b) for b in range(len(counts))]
    for b, (pool, need) in enumerate(zip(pools, counts)):
        if len(pool) < need:
            raise RuntimeError(f"{year}: token bin {b} has {len(pool)} papers, a draw needs {need}")
    generator = rng("length_matched", year)
    return np.stack([np.concatenate([generator.choice(pool, size=need, replace=False)
                                     for pool, need in zip(pools, counts)]) for _ in range(n_draws)])
