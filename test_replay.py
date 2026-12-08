import unittest
import numpy as np
from replay import expected_ndcg, ordered, replay


class RankingTests(unittest.TestCase):
    def test_ties_and_metric(self):
        ids = np.array([8, 3, 6])
        ranking = ordered(np.array([0.9, 0.9, 0.1]), ids)
        self.assertEqual([3, 8, 6], ids[ranking].tolist())
        self.assertAlmostEqual(1.0, expected_ndcg(np.array([1, 1, 0]), ranking, 2))

    def test_replay(self):
        a = replay(requests=6)
        b = replay(requests=6)
        self.assertEqual(a["first_request_top_ids"], b["first_request_top_ids"])
        for name, metrics in a["metrics"].items():
            self.assertEqual(10, len(set(a["first_request_top_ids"][name])))
            self.assertTrue(0 <= metrics["cold_share_at_k"] <= 1)
            self.assertTrue(0 < metrics["expected_ndcg_at_k"] <= 1)
            self.assertGreater(metrics["rank_p95_ms"], 0)

    def test_invalid_parameters(self):
        with self.assertRaises(ValueError):
            replay(k=0)
