import unittest
from unittest.mock import patch

from src.cluster_prior import (
    categorical_counts_to_beta_params,
    elicit_cluster_prior,
    parse_belief_label,
)


class TestCategoricalPrior(unittest.TestCase):
    def test_parse_belief_label(self) -> None:
        self.assertEqual(
            parse_belief_label('{"belief": "definitely true"}'),
            "definitely true",
        )
        self.assertIsNone(parse_belief_label('{"belief": "cannot comment"}'))
        self.assertIsNone(parse_belief_label('{"belief": "invalid"}'))

    def test_categorical_counts_to_beta_params(self) -> None:
        alpha, beta = categorical_counts_to_beta_params(
            {
                "definitely_true": 2,
                "maybe_true": 0,
                "uncertain": 0,
                "maybe_false": 0,
                "definitely_false": 0,
            }
        )
        self.assertAlmostEqual(alpha, 0.5 + 2.0)
        self.assertAlmostEqual(beta, 0.5)

    def test_mixed_counts(self) -> None:
        alpha, beta = categorical_counts_to_beta_params(
            {
                "definitely_true": 1,
                "maybe_true": 1,
                "uncertain": 1,
                "maybe_false": 0,
                "definitely_false": 0,
            }
        )
        self.assertAlmostEqual(alpha, 0.5 + 2.25)
        self.assertAlmostEqual(beta, 0.5 + 0.75)

    @patch("src.cluster_prior.chat_many")
    def test_elicit_cluster_prior(self, mock_chat_many) -> None:
        mock_chat_many.return_value = [
            '{"belief": "maybe true"}',
            '{"belief": "maybe true"}',
        ]
        alpha, beta, counts = elicit_cluster_prior(
            object(),
            user_query="Q?",
            cluster={"cluster_id": "c1", "description": "x", "tables": [], "passages": []},
            bandit_reward="finding",
            n_samples=2,
            temperature=1.0,
            silent=True,
        )
        self.assertAlmostEqual(alpha, 0.5 + 2 * 0.75)
        self.assertAlmostEqual(beta, 0.5 + 0.5)
        self.assertEqual(counts["maybe_true"], 2)
        self.assertEqual(mock_chat_many.call_args.kwargs["n"], 2)
        self.assertEqual(mock_chat_many.call_args.kwargs["feature"], "cluster_prior")

    @patch("src.cluster_prior.chat_many")
    def test_elicit_cluster_prior_all_invalid_uses_jeffreys(self, mock_chat_many) -> None:
        mock_chat_many.return_value = ['{"belief": "cannot comment"}'] * 3
        alpha, beta, counts = elicit_cluster_prior(
            object(),
            user_query="Q?",
            cluster={"cluster_id": "c1", "description": "x", "tables": [], "passages": []},
            bandit_reward="finding",
            n_samples=3,
            temperature=1.0,
            silent=True,
        )
        self.assertAlmostEqual(alpha, 0.5)
        self.assertAlmostEqual(beta, 0.5)
        self.assertEqual(sum(counts.values()), 0)


if __name__ == "__main__":
    unittest.main()
