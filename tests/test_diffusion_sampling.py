import sys
import unittest
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "DiceRec"))

from diffusion_sampling import (  # noqa: E402
    build_diffusion_schedule,
    sample_counterfactual_integrated_guidance,
)


class ZeroNoiseModel:
    def __init__(self):
        self.timesteps = []

    def __call__(self, x, timestep):
        self.timesteps.append(timestep.item())
        return torch.zeros_like(x)


class ToyVAE:
    def __init__(self):
        self.decoder = nn.ModuleList(
            [nn.Linear(2, 2, bias=False)]
        )
        with torch.no_grad():
            self.decoder[0].weight.copy_(torch.eye(2))


class DiffusionSamplingTests(unittest.TestCase):
    def setUp(self):
        self.vae = ToyVAE()
        self.orig_embedding = torch.tensor([0.1, 0.2])
        self.orig_profile = torch.zeros(2)
        self.betas, self.alphas_cumprod = build_diffusion_schedule(
            12, torch.device("cpu")
        )

    def sample(self, diffusion, **kwargs):
        return sample_counterfactual_integrated_guidance(
            self.orig_embedding,
            self.orig_profile,
            self.vae,
            diffusion,
            guidance_lambda=0.5,
            betas=self.betas,
            alphas_cumprod=self.alphas_cumprod,
            **kwargs,
        )

    def test_ddim_uses_requested_training_timesteps_and_is_deterministic(self):
        diffusion = ZeroNoiseModel()
        first = self.sample(
            diffusion, sampling_method="ddim", sampling_steps=4
        )
        self.assertEqual(diffusion.timesteps, [11, 7, 4, 0])

        diffusion.timesteps.clear()
        second = self.sample(
            diffusion, sampling_method="ddim", sampling_steps=4
        )
        self.assertEqual(diffusion.timesteps, [11, 7, 4, 0])
        torch.testing.assert_close(first, second)

    def test_ddim_applies_guidance_scale_once(self):
        diffusion = ZeroNoiseModel()
        betas, alphas_cumprod = build_diffusion_schedule(
            2, torch.device("cpu")
        )
        result = sample_counterfactual_integrated_guidance(
            self.orig_embedding,
            self.orig_profile,
            self.vae,
            diffusion,
            guidance_lambda=0.5,
            betas=betas,
            alphas_cumprod=alphas_cumprod,
            sampling_method="ddim",
            sampling_steps=1,
        )

        alpha_bar_t = alphas_cumprod[1]
        guided_noise = torch.tensor([0.0, -0.5])
        expected = (
            self.orig_embedding
            - torch.sqrt(1.0 - alpha_bar_t) * guided_noise
        ) / torch.sqrt(alpha_bar_t)
        torch.testing.assert_close(result, expected)

    def test_ddpm_uses_every_training_timestep(self):
        diffusion = ZeroNoiseModel()
        self.sample(diffusion, sampling_method="ddpm")
        self.assertEqual(diffusion.timesteps, list(range(11, -1, -1)))

    def test_ddim_rejects_invalid_step_count(self):
        with self.assertRaises(ValueError):
            self.sample(
                ZeroNoiseModel(), sampling_method="ddim", sampling_steps=13
            )


if __name__ == "__main__":
    unittest.main()
