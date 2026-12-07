import unittest
import importlib
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src' / 'DiceRec'))
eval_module = importlib.import_module('eval_embedding_diffusion')
apply_guidance = eval_module.apply_guidance
get_respaced_timesteps = eval_module.get_respaced_timesteps


class DiffusionSweepTests(unittest.TestCase):
    def test_respaced_timesteps_span_training_schedule(self):
        self.assertEqual(get_respaced_timesteps(1000, 3), [999, 500, 0])

    def test_respaced_timesteps_reject_invalid_inference_count(self):
        with self.assertRaises(ValueError):
            get_respaced_timesteps(1000, 1001)

    def test_guidance_scale_is_applied_once(self):
        noise = torch.tensor([1.0])
        preference_gradient = torch.tensor([2.0])

        guided = apply_guidance(noise, preference_gradient, 3.0)

        torch.testing.assert_close(guided, torch.tensor([-5.0]))


if __name__ == '__main__':
    unittest.main()
