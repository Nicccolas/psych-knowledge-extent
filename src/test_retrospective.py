"""Offline checks for the retrospective (exploratory) measures."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from src import knowledge_extent as ke
from src import retrospective as rt


def gaussian(n, dim=8, shift=0.0, scale=1.0, seed=0):
    X = np.random.default_rng(seed).normal(scale=scale, size=(n, dim))
    X[:, 0] += shift
    return X


class SplitTests(unittest.TestCase):
    def test_reference_split_is_half_of_each_reference_year_and_seeded(self):
        years = np.repeat([2001, 2002, 2003, 2004], [11, 10, 9, 10])
        mask = rt.reference_split(years)
        self.assertEqual([int(mask[years == y].sum()) for y in (2001, 2002, 2003, 2004)], [5, 5, 4, 0])
        np.testing.assert_array_equal(mask, rt.reference_split(years))

    def test_centroid_samples_avoid_the_reference_and_are_disjoint(self):
        years = np.repeat([2001, 2004], [20, 20])
        mask = rt.reference_split(years)
        samples = rt.centroid_samples(years, mask, (2001, 2004), size=8)
        a, b = samples[2001]
        self.assertIsNone(b)                                   # only 10 measurement-half papers
        self.assertFalse(mask[a].any())
        a, b = samples[2004]
        self.assertEqual(len(set(a) & set(b)), 0)
        self.assertTrue((years[np.concatenate([a, b])] == 2004).all())
        with self.assertRaisesRegex(RuntimeError, "only 10 papers"):
            rt.centroid_samples(years, mask, (2001,), size=11)


class LocationTests(unittest.TestCase):
    def test_spread_drift_identity_is_exact(self):
        X, r = gaussian(500, shift=0.7), np.full(8, 0.3)
        parts = rt.spread_drift(X, r)
        self.assertAlmostEqual(parts["total"], parts["spread"] + parts["drift"], places=10)

    def test_bias_corrected_drift_is_near_zero_without_drift_and_recovers_a_shift(self):
        same = [rt.centroid_drift(gaussian(500, seed=2 * i), gaussian(500, seed=2 * i + 1)) for i in range(200)]
        self.assertGreater(np.mean([d["raw"] for d in same]), 0.15)   # the raw distance is pure noise here
        excess = np.mean([d["raw"] ** 2 - d["no_drift"] ** 2 for d in same])
        self.assertLess(abs(excess), 0.003)                            # unbiased on the squared scale
        moved = rt.centroid_drift(gaussian(2_000, seed=1), gaussian(2_000, shift=0.5, seed=2))
        self.assertAlmostEqual(moved["corrected"], 0.5, delta=0.05)

    def test_corrected_distance_matrix_matches_pairwise_drift(self):
        samples = [gaussian(300, shift=s, seed=i) for i, s in enumerate((0.0, 0.4, 1.0))]
        matrix = rt.corrected_distances([X.mean(axis=0) for X in samples], [rt.centroid_noise(X) for X in samples])
        self.assertAlmostEqual(matrix[0, 2], rt.centroid_drift(samples[0], samples[2])["corrected"], places=8)
        np.testing.assert_allclose(np.diag(matrix), 0)
        np.testing.assert_allclose(matrix, matrix.T)

    def test_shift_share_terms_sum_to_the_total(self):
        R, X = gaussian(400, seed=3), gaussian(500, shift=0.5, seed=4)
        g_r = np.where(np.arange(400) < 300, "a", "b")
        g_x = np.where(np.arange(500) < 200, "a", "b")
        components, groups = rt.shift_share(X, g_x, R, g_r)
        np.testing.assert_allclose(components["mix"] + components["within"] + components["interaction"],
                                   components["total"], atol=1e-12)
        self.assertEqual(groups.set_index("group").loc["a", "papers"], 200)
        shares = rt.projection_shares({k: components[k] for k in ("mix", "within", "interaction")}, components["total"])
        self.assertAlmostEqual(shares["projection"].sum(), np.linalg.norm(components["total"]), places=10)
        with self.assertRaisesRegex(RuntimeError, "missing"):
            rt.shift_share(X, np.full(500, "a"), R, g_r)

    def test_shift_share_attributes_a_pure_mix_change_to_mix(self):
        rng = np.random.default_rng(5)
        a, b = np.zeros(4), np.array([4.0, 0, 0, 0])
        R = np.vstack([a + 0.01 * rng.normal(size=(500, 4)), b + 0.01 * rng.normal(size=(500, 4))])
        X = np.vstack([a + 0.01 * rng.normal(size=(200, 4)), b + 0.01 * rng.normal(size=(800, 4))])
        components, _ = rt.shift_share(X, np.repeat(["a", "b"], [200, 800]), R, np.repeat(["a", "b"], 500))
        shares = rt.projection_shares({k: components[k] for k in ("mix", "within", "interaction")}, components["total"])
        self.assertGreater(shares.loc["mix", "projection"] / np.linalg.norm(components["total"]), 0.99)


class NeighbourTests(unittest.TestCase):
    def test_knn_matches_brute_force_and_excludes_self(self):
        X = gaussian(120, seed=7)
        idx, dist = rt.knn_from_squared(rt.squared_distances(X), k=5)
        full = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)
        np.fill_diagonal(full, np.inf)
        np.testing.assert_array_equal(idx, np.argsort(full, axis=1)[:, :5])
        np.testing.assert_allclose(dist, np.sort(full, axis=1)[:, :5], atol=1e-9)


class StructureTests(unittest.TestCase):
    def test_participation_ratio_and_components(self):
        self.assertAlmostEqual(rt.participation_ratio(np.ones(10)), 10.0)
        self.assertAlmostEqual(rt.participation_ratio([1.0, 0, 0]), 1.0)
        self.assertEqual(rt.n_components_for([5.0, 3.0, 1.0, 1.0], 0.8), 2)
        eigenvalues = rt.covariance_eigenvalues(gaussian(20_000, dim=6, seed=12))
        self.assertAlmostEqual(rt.participation_ratio(eigenvalues), 6.0, delta=0.1)
        self.assertTrue((np.diff(eigenvalues) <= 0).all())

    def test_subspace_overlap(self):
        U = np.eye(6)[:, :2]
        self.assertAlmostEqual(rt.subspace_overlap(U, U), 1.0)
        self.assertAlmostEqual(rt.subspace_overlap(U, np.eye(6)[:, 2:4]), 0.0)
        X = gaussian(3_000, dim=6, seed=13) * np.array([5, 4, 1, 1, 1, 1])
        self.assertGreater(rt.subspace_overlap(rt.top_components(X, 2), U), 0.95)


class LengthMatchingTests(unittest.TestCase):
    def test_allocate_sums_to_size(self):
        counts = rt.allocate([0.105, 0.095, 0.3, 0.5], 1000)
        self.assertEqual(counts.sum(), 1000)
        np.testing.assert_array_equal(counts, [105, 95, 300, 500])

    def test_length_matched_draws_hit_the_target_bins(self):
        reference = np.random.default_rng(16).integers(50, 300, size=5_000)
        edges, shares = rt.length_bins(reference)
        counts = rt.allocate(shares, 100)
        tokens = np.random.default_rng(17).integers(40, 500, size=3_000)  # longer on average than the reference
        draws = rt.length_matched_indices(tokens, edges, counts, 2024, n_draws=5)
        for row in draws:
            self.assertEqual(len(set(row)), 100)
            np.testing.assert_array_equal(np.bincount(np.digitize(tokens[row], edges), minlength=10), counts)
        np.testing.assert_array_equal(draws, rt.length_matched_indices(tokens, edges, counts, 2024, n_draws=5))
        with self.assertRaisesRegex(RuntimeError, "token bin 0"):
            rt.length_matched_indices(np.full(100, 400), edges, counts, 2024, n_draws=1)


class DrawMetricTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(18)
        self.years = (2001, 2002)
        self.X = rng.normal(size=(2 * 80, 6)).astype(np.float32)
        self.papers = pd.DataFrame({"openalex_id": [f"W{i}" for i in range(160)],
                                    "publication_year": np.repeat(self.years, 80),
                                    "n_tokens": rng.integers(50, 400, size=160)})
        self.r = np.zeros(6)

    def test_own_centroid_max_equals_the_ke_statistic_for_the_same_draws(self):
        X_year = self.X[:80].astype(np.float64)
        frame, nn1 = rt.year_metric_draws(X_year, 2001, self.r, self.papers["n_tokens"].to_numpy()[:80],
                                          n_draws=4, size=30)
        ke_max, ke_p95, _ = ke.distance_stats(X_year, ke.draw_indices(80, 2001, n_draws=4, size=30))
        np.testing.assert_allclose(frame["dist_max"], ke_max)
        np.testing.assert_allclose(frame["dist_p95"], ke_p95)
        self.assertEqual(nn1.shape, (4, 30))
        extent = rt.extent_draws(X_year, 2001, self.r, n_draws=4, size=30)
        np.testing.assert_allclose(extent["dist_max"], ke_max)
        np.testing.assert_allclose(extent["ref_max"], frame["ref_max"])

    def test_first_draws_match_a_longer_run(self):
        np.testing.assert_array_equal(ke.draw_indices(80, 2001, n_draws=4, size=30),
                                      ke.draw_indices(80, 2001, n_draws=10, size=30)[:4])

    def test_metric_draws_cache_is_reused_only_for_the_same_inputs(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "draw_metrics.parquet"
            first, nn1 = rt.metric_draws(self.X, self.papers, self.r, self.years, output, n_draws=3, size=30)
            self.assertEqual(len(first), 6)
            self.assertTrue(output.with_suffix(".nn1.npy").exists())
            again, nn1_again = rt.metric_draws(self.X, self.papers, self.r, self.years, output, n_draws=3, size=30)
            pd.testing.assert_frame_equal(first, again)
            np.testing.assert_array_equal(nn1, nn1_again)
            moved, _ = rt.metric_draws(self.X, self.papers, self.r + 1, self.years, output, n_draws=3, size=30)
            self.assertFalse(np.allclose(moved["ref_max"], first["ref_max"]))
            np.testing.assert_allclose(moved["dist_max"], first["dist_max"])


if __name__ == "__main__":
    unittest.main()
