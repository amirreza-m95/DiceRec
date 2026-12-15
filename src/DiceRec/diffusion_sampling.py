import torch


DEFAULT_DIFFUSION_TIMESTEPS = 1000
DEFAULT_DDIM_STEPS = 10


def build_diffusion_schedule(num_timesteps, device):
    if num_timesteps < 1:
        raise ValueError("num_timesteps must be positive")

    betas = torch.linspace(1e-4, 0.02, num_timesteps, device=device)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    return betas, alphas_cumprod


def _decode_embedding(embedding, vae):
    decoded = embedding.unsqueeze(0)
    for layer in vae.decoder:
        decoded = layer(decoded)
    return decoded.squeeze(0)


def _sampling_timesteps(num_timesteps, sampling_method, sampling_steps):
    if sampling_method == "ddpm":
        return list(range(num_timesteps - 1, -1, -1))
    if sampling_method != "ddim":
        raise ValueError("sampling_method must be 'ddim' or 'ddpm'")
    if not 1 <= sampling_steps <= num_timesteps:
        raise ValueError("sampling_steps must be between 1 and num_timesteps")

    return (
        torch.linspace(num_timesteps - 1, 0, steps=sampling_steps)
        .round()
        .to(torch.long)
        .tolist()
    )


def sample_counterfactual_integrated_guidance(
    orig_embedding,
    orig_profile,
    vae,
    diffusion,
    guidance_lambda,
    betas,
    alphas_cumprod,
    sampling_method="ddim",
    sampling_steps=DEFAULT_DDIM_STEPS,
):
    num_timesteps = betas.shape[0]
    if alphas_cumprod.shape[0] != num_timesteps:
        raise ValueError("betas and alphas_cumprod must have the same length")

    timesteps = _sampling_timesteps(
        num_timesteps, sampling_method, sampling_steps
    )
    x = orig_embedding.clone().detach().unsqueeze(0)
    user_items = torch.where(orig_profile == 1)[0]

    for step_index, timestep in enumerate(timesteps):
        t_tensor = torch.full(
            (1,), timestep, dtype=torch.long, device=x.device
        )
        with torch.no_grad():
            base_noise_pred = diffusion(x, t_tensor)

        x.requires_grad_(True)
        preferences = _decode_embedding(x.squeeze(0), vae)
        masked_preferences = preferences.clone()
        masked_preferences[user_items] = float("-inf")
        top_item = torch.argmax(masked_preferences)
        grad = torch.autograd.grad(preferences[top_item], x)[0]
        guided_noise_pred = base_noise_pred - guidance_lambda * grad

        if sampling_method == "ddim":
            alpha_bar_t = alphas_cumprod[timestep]
            previous_timestep = (
                timesteps[step_index + 1]
                if step_index + 1 < len(timesteps)
                else -1
            )
            alpha_bar_previous = (
                alphas_cumprod[previous_timestep]
                if previous_timestep >= 0
                else torch.ones((), device=x.device, dtype=x.dtype)
            )
            predicted_x0 = (
                x - torch.sqrt(1.0 - alpha_bar_t) * guided_noise_pred
            ) / torch.sqrt(alpha_bar_t)
            x = (
                torch.sqrt(alpha_bar_previous) * predicted_x0
                + torch.sqrt(1.0 - alpha_bar_previous) * guided_noise_pred
            )
        else:
            alpha_t = 1.0 - betas[timestep]
            alpha_bar_t = alphas_cumprod[timestep]
            noise = torch.randn_like(x) if timestep > 0 else torch.zeros_like(x)
            coef1 = 1.0 / torch.sqrt(alpha_t)
            coef2 = (1.0 - alpha_t) / torch.sqrt(1.0 - alpha_bar_t)
            x = (
                coef1 * (x - coef2 * guided_noise_pred)
                + torch.sqrt(betas[timestep]) * noise
            )

        x = x.detach()

    return x.squeeze(0)
