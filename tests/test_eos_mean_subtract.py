import math
import unittest

import torch

from surgical_erase.aligners.eos_mean_subtract import (
    compare_top_and_random_subtraction,
)


class EosMeanSubtractTest(unittest.TestCase):
    def test_top_and_random_have_matched_count_and_edit_norm(self):
        hidden = torch.tensor(
            [
                [9.0, 9.0],
                [3.0, 0.0],
                [1.0, 1.0],
                [-1.0, 0.0],
                [8.0, 8.0],
            ]
        )
        direction = torch.tensor([2.0, 0.0])
        content_mask = torch.tensor([False, True, True, True, False])

        result = compare_top_and_random_subtraction(
            hidden, direction, content_mask, top_k=3, random_seed=11
        )

        self.assertEqual(result.effective_k, 2)
        self.assertEqual(result.top.selected_indices.tolist(), [1, 2])
        self.assertEqual(len(result.random.selected_indices), result.effective_k)
        self.assertTrue(content_mask[result.random.selected_indices].all())
        self.assertAlmostEqual(result.top.delta_l2, result.random.delta_l2)
        self.assertAlmostEqual(result.top.delta_l2, math.sqrt(2) * 2.0, places=6)
        self.assertTrue(torch.equal(result.top.edited[0], hidden[0]))
        self.assertTrue(torch.equal(result.top.edited[4], hidden[4]))
        self.assertTrue(torch.equal(hidden[1], torch.tensor([3.0, 0.0])))

    def test_subtraction_uses_raw_direction_magnitude(self):
        hidden = torch.tensor([[0.0, 0.0], [4.0, 0.0], [0.0, 0.0]])
        direction = torch.tensor([2.0, 0.0])
        content_mask = torch.tensor([False, True, False])

        result = compare_top_and_random_subtraction(
            hidden, direction, content_mask, top_k=1, strength=0.25
        )

        expected = torch.tensor([3.5, 0.0])
        self.assertTrue(torch.equal(result.top.edited[1], expected))
        self.assertTrue(torch.equal(result.random.edited[1], expected))

    def test_ties_are_stable_and_random_selection_is_reproducible(self):
        hidden = torch.tensor(
            [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 0.0], [0.0, 0.0]]
        )
        direction = torch.tensor([1.0, 1.0])
        content_mask = torch.tensor([False, True, True, True, False])

        first = compare_top_and_random_subtraction(
            hidden, direction, content_mask, top_k=2, random_seed=7
        )
        second = compare_top_and_random_subtraction(
            hidden, direction, content_mask, top_k=2, random_seed=7
        )

        self.assertEqual(first.top.selected_indices.tolist(), [1, 2])
        self.assertTrue(
            torch.equal(first.random.selected_indices, second.random.selected_indices)
        )

    def test_no_positive_token_returns_two_unchanged_sequences(self):
        hidden = torch.tensor([[0.0, 0.0], [-1.0, 0.0], [0.0, 0.0]])
        direction = torch.tensor([1.0, 0.0])
        content_mask = torch.tensor([False, True, False])

        result = compare_top_and_random_subtraction(hidden, direction, content_mask)

        self.assertEqual(result.effective_k, 0)
        self.assertTrue(torch.equal(result.top.edited, hidden))
        self.assertTrue(torch.equal(result.random.edited, hidden))
        self.assertEqual(result.top.delta_l2, 0.0)
        self.assertEqual(result.random.delta_l2, 0.0)

    def test_invalid_inputs_are_rejected(self):
        hidden = torch.ones(1, 2)
        with self.assertRaisesRegex(ValueError, "non-zero"):
            compare_top_and_random_subtraction(
                hidden, torch.zeros(2), torch.tensor([True])
            )
        with self.assertRaisesRegex(ValueError, "boolean"):
            compare_top_and_random_subtraction(
                hidden, torch.ones(2), torch.tensor([1])
            )


if __name__ == "__main__":
    unittest.main()
