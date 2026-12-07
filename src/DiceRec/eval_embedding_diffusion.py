import torch
import numpy as np
import pandas as pd
from pathlib import Path
import sys
import os
import pickle
import argparse
import random
from scipy.stats import ttest_rel

# Add LXR directory to path for imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'LXR')))
from recommenders_architecture import VAE
from diffusion_model import DiffusionMLP, TransformerDiffusionModel

# === DATASET CONFIGURATIONS ===
DATASET_CONFIGS = {
    'ml1m': {
        'test_data_path': 'datasets/lxr-CE/ML1M/test_data_ML1M.csv',
        'vae_checkpoint_path': 'checkpoints/recommenders/VAE/VAE_ML1M_4_28_128newbest.pt',
        'diffusion_model_path': 'checkpoints/diffusionModels/diffusion_transformer_ml1m_best.pth',
        'user_history_dim': 3381,
        'inference_steps': 50,
        'guidance_lambda': 3.0,
        'model_type': 'transformer',
        'model_config': {
            'embedding_dim': 256,
            'hidden_dim': 256,
            'num_layers': 6,
            'num_heads': 8,
            'dropout': 0.1
        }
    },
    'pinterest': {
        'test_data_path': 'datasets/lxr-CE/Pinterest/test_data_Pinterest.csv',
        'vae_checkpoint_path': 'checkpoints/recommenders/VAE/VAE_Pinterest_8_12_128newbest.pt',
        'diffusion_model_path': 'checkpoints/diffusionModels/diffusion_transformer_pinterest_best_aug14_loss052.pth',
        'user_history_dim': 9362,
        'inference_steps': 30,
        'guidance_lambda': 2.0,
        'model_type': 'transformer',
        'model_config': {
            'embedding_dim': 256,
            'hidden_dim': 256,
            'num_layers': 6,
            'num_heads': 8,
            'dropout': 0.1
        }
    },
    'yahoo': {
        'test_data_path': 'datasets/lxr-CE/Yahoo/test_data_Yahoo.csv',
        'vae_checkpoint_path': 'checkpoints/recommenders/VAE/VAE_Yahoo_0_32_256newbest.pt',
        'diffusion_model_path': 'checkpoints/diffusionModels/diffusion_transformer_yahoo_best.pth',
        'user_history_dim': 4604,
        'inference_steps': 100,
        'guidance_lambda': 2.5,
        'model_type': 'transformer',
        'model_config': {
            'embedding_dim': 256,
            'hidden_dim': 256,
            'num_layers': 6,
            'num_heads': 8,
            'dropout': 0.1
        }
    }
}

# === GLOBAL CONFIGURATION ===
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
EMBEDDING_DIM = 256  # Latent dimension of VAE
NUM_BINS = 10  # Number of bins for evaluation (10% increments)
TRAINING_TIMESTEPS = 1000

# VAE config (should match training)
VAE_config = {
    "enc_dims": [256, 256],
    "dropout": 0.5,
    "anneal_cap": 0.2,
    "total_anneal_steps": 200000
}

METRIC_NAMES = [
    'DEL', 'INS', 'NDCG',
    'POS_at_1', 'POS_at_5', 'POS_at_10', 'POS_at_20', 'POS_at_50', 'POS_at_100',
    'NEG_at_1', 'NEG_at_5', 'NEG_at_10', 'NEG_at_20', 'NEG_at_50', 'NEG_at_100'
]

def compute_mean_std_from_per_user(per_user_metrics):
    """
    Compute mean and sample std (ddof=1) across users for each metric and bin.
    Args:
        per_user_metrics: dict[str, np.ndarray] where each array is (num_users, num_bins+1)
    Returns:
        tuple(dict, dict): means_by_bin, stds_by_bin
    """
    means_by_bin = {}
    stds_by_bin = {}
    for metric_name, values in per_user_metrics.items():
        means_by_bin[metric_name] = np.mean(values, axis=0)
        if values.shape[0] > 1:
            stds_by_bin[metric_name] = np.std(values, axis=0, ddof=1)
        else:
            stds_by_bin[metric_name] = np.zeros(values.shape[1])
    return means_by_bin, stds_by_bin

def compute_paired_ttest(method_per_user_metrics, baseline_per_user_metrics):
    """Compare per-user metric arrays from evaluations of the same users."""
    stats_results = {}
    for metric_name in METRIC_NAMES:
        if metric_name not in method_per_user_metrics or metric_name not in baseline_per_user_metrics:
            continue

        method_vals = np.asarray(method_per_user_metrics[metric_name])
        baseline_vals = np.asarray(baseline_per_user_metrics[metric_name])

        if method_vals.ndim != 2 or baseline_vals.ndim != 2:
            continue
        if method_vals.shape != baseline_vals.shape:
            raise ValueError(
                f"Paired results for {metric_name} must have matching shapes; "
                f"got {method_vals.shape} and {baseline_vals.shape}."
            )

        n_bins = method_vals.shape[1]
        t_stat_by_bin = np.zeros(n_bins)
        p_value_by_bin = np.ones(n_bins)
        mean_diff_by_bin = np.zeros(n_bins)
        cohen_d_by_bin = np.zeros(n_bins)

        differences = method_vals - baseline_vals
        t_stats, p_values = ttest_rel(method_vals, baseline_vals, axis=0, nan_policy='omit')
        t_stat_by_bin[:] = np.where(np.isfinite(t_stats), t_stats, 0.0)
        p_value_by_bin[:] = np.where(np.isfinite(p_values), p_values, 1.0)

        for j in range(n_bins):
            mean_diff = np.nanmean(differences[:, j])
            std_diff = np.nanstd(differences[:, j], ddof=1)
            cohen_d = mean_diff / std_diff if np.isfinite(std_diff) and std_diff > 0 else 0.0
            mean_diff_by_bin[j] = float(mean_diff) if np.isfinite(mean_diff) else 0.0
            cohen_d_by_bin[j] = float(cohen_d) if np.isfinite(cohen_d) else 0.0

        method_overall = np.mean(method_vals, axis=1)
        baseline_overall = np.mean(baseline_vals, axis=1)
        overall_differences = method_overall - baseline_overall
        t_stat_overall, p_value_overall = ttest_rel(
            method_overall, baseline_overall, nan_policy='omit'
        )

        mean_diff_overall = np.nanmean(method_overall) - np.nanmean(baseline_overall)
        std_diff_overall = np.nanstd(overall_differences, ddof=1)
        cohen_d_overall = (
            mean_diff_overall / std_diff_overall
            if np.isfinite(std_diff_overall) and std_diff_overall > 0
            else 0.0
        )

        stats_results[metric_name] = {
            't_stat_by_bin': t_stat_by_bin,
            'p_value_by_bin': p_value_by_bin,
            'mean_diff_by_bin': mean_diff_by_bin,
            'cohen_d_by_bin': cohen_d_by_bin,
            't_stat_overall': float(t_stat_overall) if np.isfinite(t_stat_overall) else 0.0,
            'p_value_overall': float(p_value_overall) if np.isfinite(p_value_overall) else 1.0,
            'mean_diff_overall': float(mean_diff_overall) if np.isfinite(mean_diff_overall) else 0.0,
            'cohen_d_overall': float(cohen_d_overall) if np.isfinite(cohen_d_overall) else 0.0
        }

    return stats_results

def load_evaluation_results(results_path):
    """Load saved per-user evaluation results and their user IDs."""
    with open(results_path, 'rb') as f:
        results = pickle.load(f)

    if not isinstance(results, dict):
        raise ValueError("Results file must contain a dictionary.")

    if 'per_user_metrics' not in results:
        raise ValueError(
            "Results file does not contain 'per_user_metrics'. "
            "Re-run the evaluation with this version of the script."
        )

    if 'user_ids' not in results:
        raise ValueError(
            "Results file does not contain 'user_ids'; rerun the baseline so "
            "paired comparisons can verify that the same users were evaluated."
        )

    return results

def get_respaced_timesteps(training_timesteps, inference_steps):
    """Select descending training-timestep indices spanning the full schedule."""
    if training_timesteps < 1:
        raise ValueError("training_timesteps must be positive.")
    if inference_steps < 1 or inference_steps > training_timesteps:
        raise ValueError(
            "inference_steps must be between 1 and training_timesteps "
            f"(got {inference_steps} and {training_timesteps})."
        )
    return torch.linspace(
        training_timesteps - 1, 0, steps=inference_steps
    ).round().to(torch.int64).tolist()

def apply_guidance(noise_prediction, preference_gradient, guidance_lambda):
    """Apply the guidance scale once to the preference gradient."""
    return noise_prediction - guidance_lambda * preference_gradient

def create_diffusion_model(model_type, model_config):
    """
    Create diffusion model based on type and configuration.
    Args:
        model_type: 'transformer' or 'mlp'
        model_config: Model-specific configuration
    Returns:
        Diffusion model
    """
    if model_type == 'transformer':
        return TransformerDiffusionModel(**model_config).to(DEVICE)
    elif model_type == 'mlp':
        return DiffusionMLP(model_config['embedding_dim']).to(DEVICE)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

def load_test_users(test_data_path, user_history_dim):
    """
    Load test user profiles from CSV. Ensures only item columns are used.
    Args:
        test_data_path: Path to test data CSV file
        user_history_dim: Number of items in the dataset
    Returns:
        - user_profiles: np.ndarray of shape (num_users, USER_HISTORY_DIM)
        - user_indices: user IDs or DataFrame indices
    """
    df = pd.read_csv(test_data_path, index_col=0)
    if isinstance(df, pd.DataFrame):
        if 'user_id' in df.columns:
            df = df.drop(columns=['user_id'])
        df = df.iloc[:, :user_history_dim]
        return df.values.astype(np.float32), df.index.values
    else:
        raise ValueError("Test data could not be loaded as a DataFrame.")

def get_embedding(user_tensor, vae):
    """
    Pass a user profile through the VAE encoder to get the mean embedding.
    Args:
        user_tensor: torch.Tensor of shape (1, USER_HISTORY_DIM)
        vae: trained VAE model
    Returns:
        mu_q: torch.Tensor of shape (1, EMBEDDING_DIM)
    """
    h = torch.nn.functional.normalize(user_tensor, dim=-1)
    h = torch.nn.functional.dropout(h, p=vae.dropout, training=False)
    for layer in vae.encoder:
        h = layer(h)
    mu_q = h[:, :vae.enc_dims[-1]]
    return mu_q

def decode_embedding(embedding, vae):
    """
    Pass an embedding through the VAE decoder to get item preference scores.
    Args:
        embedding: torch.Tensor of shape (EMBEDDING_DIM,)
        vae: trained VAE model
    Returns:
        scores: torch.Tensor of shape (USER_HISTORY_DIM,)
    """
    h = embedding.unsqueeze(0)
    for layer in vae.decoder:
        h = layer(h)
    return h.squeeze(0)

def get_top_k(user_tensor, recommender):
    """
    Get the full sorted list of recommended items for a user profile.
    Args:
        user_tensor: torch.Tensor of shape (USER_HISTORY_DIM,)
        recommender: VAE model
    Returns:
        dict: {item_index: score}, sorted by score descending
    """
    with torch.no_grad():
        scores = recommender(user_tensor.unsqueeze(0)).squeeze(0)
        # Mask out items the user already has
        scores[user_tensor > 0] = float('-inf')
        sorted_indices = torch.argsort(scores, descending=True)
        return {i.item(): scores[i].item() for i in sorted_indices}

def get_index_in_the_list(user_tensor, item_id, recommender):
    """
    Get the rank of a specific item in the recommendation list.
    Args:
        user_tensor: torch.Tensor of shape (USER_HISTORY_DIM,)
        item_id: int
        recommender: VAE model
    Returns:
        int: rank (0-based)
    """
    with torch.no_grad():
        scores = recommender(user_tensor.unsqueeze(0)).squeeze(0)
        scores[user_tensor > 0] = float('-inf')
        sorted_indices = torch.argsort(scores, descending=True)
        try:
            rank = torch.where(sorted_indices == item_id)[0].item()
            return rank
        except:
            return len(scores) - 1

def get_ndcg(ranked_list, item_id, k=10):
    """
    Compute NDCG@k for a ranked list and a target item.
    Args:
        ranked_list: list of item indices
        item_id: int
        k: int
    Returns:
        float: NDCG score
    """
    if item_id in ranked_list[:k]:
        idx = ranked_list[:k].index(item_id)
        return 1.0 / np.log2(idx + 2)
    return 0.0

def recommender_run(user_tensor, recommender, item_tensor, item_id):
    """
    Get the recommender's score for a specific item given a user profile.
    Args:
        user_tensor: torch.Tensor of shape (USER_HISTORY_DIM,)
        recommender: VAE model
        item_tensor: torch.Tensor (not used here, for compatibility)
        item_id: int
    Returns:
        float: score for item_id
    """
    with torch.no_grad():
        scores = recommender(user_tensor.unsqueeze(0)).squeeze(0)
        return scores[item_id]

def sample_counterfactual_integrated_guidance(
    orig_embedding,
    orig_profile,
    vae,
    diffusion,
    guidance_lambda,
    timestep_indices,
    alphas_cumprod
):
    """
    Generate counterfactual embedding with guidance integrated into the diffusion process.
    This approach modifies the noise prediction to incorporate guidance directly.
    
    Args:
        orig_embedding: torch.Tensor (EMBEDDING_DIM,)
        orig_profile: torch.Tensor (USER_HISTORY_DIM,)
        vae: VAE model
        diffusion: Diffusion model
        guidance_lambda: float
        timestep_indices: descending indices into the trained diffusion schedule
        alphas_cumprod: cumulative alpha values from the trained schedule
    Returns:
        torch.Tensor: counterfactual embedding (EMBEDDING_DIM,)
    """
    x = orig_embedding.clone().detach().unsqueeze(0)
    
    for step_index, t in enumerate(timestep_indices):
        previous_t = (
            timestep_indices[step_index + 1]
            if step_index + 1 < len(timestep_indices)
            else -1
        )
        t_tensor = torch.full((1,), t, dtype=torch.long, device=DEVICE)
        
        # Get base noise prediction
        with torch.no_grad():
            base_noise_pred = diffusion(x, t_tensor)
        
        if guidance_lambda == 0:
            guided_noise_pred = base_noise_pred
        else:
            x.requires_grad_(True)
            cf_preferences = decode_embedding(x.squeeze(0), vae)
            user_items = torch.where(orig_profile == 1)[0]

            cf_preferences_masked = cf_preferences.clone()
            cf_preferences_masked[user_items] = float('-inf')
            top1_idx = torch.argmax(cf_preferences_masked)
            preference_gradient = torch.autograd.grad(
                cf_preferences[top1_idx], x
            )[0]
            guided_noise_pred = apply_guidance(
                base_noise_pred, preference_gradient, guidance_lambda
            )

        alpha_bar_t = alphas_cumprod[t]
        alpha_bar_previous = (
            alphas_cumprod[previous_t]
            if previous_t >= 0
            else torch.ones((), device=DEVICE, dtype=alphas_cumprod.dtype)
        )
        alpha_transition = alpha_bar_t / alpha_bar_previous
        beta_transition = 1.0 - alpha_transition

        predicted_x0 = (
            x - torch.sqrt(1.0 - alpha_bar_t) * guided_noise_pred
        ) / torch.sqrt(alpha_bar_t)
        coef_x0 = (
            torch.sqrt(alpha_bar_previous)
            * beta_transition
            / (1.0 - alpha_bar_t)
        )
        coef_xt = (
            torch.sqrt(alpha_transition)
            * (1.0 - alpha_bar_previous)
            / (1.0 - alpha_bar_t)
        )
        x_previous_mean = coef_x0 * predicted_x0 + coef_xt * x

        if previous_t >= 0:
            x = x_previous_mean + torch.sqrt(beta_transition) * torch.randn_like(x)
        else:
            x = x_previous_mean
        x = x.detach()
        
    return x.squeeze(0)

def single_user_metrics_embedding_diffusion(user_vector, user_tensor, item_id, cf_embedding, vae, recommender, user_history_dim):
    """
    For a single user, rank their items by importance (from decoded cf_embedding),
    then remove items in 10% increments and compute metrics at each step.
    Args:
        user_vector: np.ndarray (original binary profile)
        user_tensor: torch.Tensor (original binary profile)
        item_id: int (top recommended item)
        cf_embedding: torch.Tensor (counterfactual embedding)
        vae: VAE model
        recommender: VAE model (for scoring)
        user_history_dim: int (number of items in dataset)
    Returns:
        list of np.ndarray: metrics for each bin
    """
    # Decode counterfactual embedding to get importance scores
    cf_preferences = decode_embedding(cf_embedding, vae)
    
    # Get items the user has and their importance scores
    user_items = torch.where(user_tensor == 1)[0]
    user_hist_size = len(user_items)
    
    if user_hist_size == 0:
        # User has no items, return default metrics
        return [np.zeros(NUM_BINS + 1) for _ in range(15)]
    
    # Sort items by importance (highest first for removal)
    item_scores = cf_preferences[user_items]
    sorted_indices_pos = torch.argsort(item_scores, descending=True)
    sorted_items_pos = user_items[sorted_indices_pos]
    sorted_indices_neg = torch.argsort(item_scores, descending=False)
    sorted_items_neg = user_items[sorted_indices_neg]
    
    # Create bins (10% increments)
    bins = [0] + [len(x) for x in np.array_split(np.arange(user_hist_size), NUM_BINS, axis=0)]
    
    # Initialize metric arrays
    POS_at_1 = [0] * len(bins)
    POS_at_5 = [0] * len(bins)
    POS_at_10 = [0] * len(bins)
    POS_at_20 = [0] * len(bins)
    POS_at_50 = [0] * len(bins)
    POS_at_100 = [0] * len(bins)
    
    NEG_at_1 = [0] * len(bins)
    NEG_at_5 = [0] * len(bins)
    NEG_at_10 = [0] * len(bins)
    NEG_at_20 = [0] * len(bins)
    NEG_at_50 = [0] * len(bins)
    NEG_at_100 = [0] * len(bins)
    
    DEL = [0.0] * len(bins)
    INS = [0.0] * len(bins)
    NDCG = [0.0] * len(bins)
    
    total_items = 0
    for i in range(len(bins)):
        total_items += bins[i]
        
        # POS: remove most important items
        masked_profile_pos = user_tensor.clone()
        if total_items > 0:
            items_to_remove_pos = sorted_items_pos[:total_items]
            masked_profile_pos[items_to_remove_pos] = 0
        
        # NEG: remove least important items
        masked_profile_neg = user_tensor.clone()
        if total_items > 0:
            items_to_remove_neg = sorted_items_neg[:total_items]
            masked_profile_neg[items_to_remove_neg] = 0
        
        # Get ranked lists
        POS_ranked_list = get_top_k(masked_profile_pos, recommender)
        
        if item_id in list(POS_ranked_list.keys()):
            POS_index = list(POS_ranked_list.keys()).index(item_id) + 1
        else:
            POS_index = user_history_dim
        
        NEG_index = get_index_in_the_list(masked_profile_neg, item_id, recommender) + 1
        
        # Calculate metrics
        POS_at_1[i] = 1 if POS_index <= 1 else 0
        POS_at_5[i] = 1 if POS_index <= 5 else 0
        POS_at_10[i] = 1 if POS_index <= 10 else 0
        POS_at_20[i] = 1 if POS_index <= 20 else 0
        POS_at_50[i] = 1 if POS_index <= 50 else 0
        POS_at_100[i] = 1 if POS_index <= 100 else 0
        
        NEG_at_1[i] = 1 if NEG_index <= 1 else 0
        NEG_at_5[i] = 1 if NEG_index <= 5 else 0
        NEG_at_10[i] = 1 if NEG_index <= 10 else 0
        NEG_at_20[i] = 1 if NEG_index <= 20 else 0
        NEG_at_50[i] = 1 if NEG_index <= 50 else 0
        NEG_at_100[i] = 1 if NEG_index <= 100 else 0
        
        # Calculate DEL and INS
        item_tensor = torch.zeros(user_history_dim, device=DEVICE)
        item_tensor[item_id] = 1.0
        DEL[i] = float(recommender_run(masked_profile_pos, recommender, item_tensor, item_id).detach().cpu().numpy())
        INS[i] = float(recommender_run(user_tensor - masked_profile_pos, recommender, item_tensor, item_id).detach().cpu().numpy())
        NDCG[i] = get_ndcg(list(POS_ranked_list.keys()), item_id)
    
    res = [DEL, INS, NDCG, POS_at_1, POS_at_5, POS_at_10, POS_at_20, POS_at_50, POS_at_100, 
           NEG_at_1, NEG_at_5, NEG_at_10, NEG_at_20, NEG_at_50, NEG_at_100]
    
    for i in range(len(res)):
        res[i] = np.array(res[i])
    
    return res

def evaluate_embedding_diffusion(
    dataset_name,
    num_users=None,
    baseline_results_path=None,
    output_file=None,
    guidance_lambda=None,
    inference_steps=None,
    seed=0
):
    """
    Main evaluation loop for a specific dataset.
    Args:
        dataset_name: Name of the dataset ('ml1m' or 'pinterest')
        num_users: Number of users to evaluate (None for all users)
        baseline_results_path: Optional path to baseline results for comparison
        output_file: Optional custom output file path
        guidance_lambda: Optional guidance scale override
        inference_steps: Optional number of sampling steps
        seed: Random seed for reproducible sampling
    """
    if dataset_name not in DATASET_CONFIGS:
        raise ValueError(f"Dataset '{dataset_name}' not supported. Available datasets: {list(DATASET_CONFIGS.keys())}")
    
    config = DATASET_CONFIGS[dataset_name]
    guidance_lambda = (
        config['guidance_lambda'] if guidance_lambda is None else guidance_lambda
    )
    inference_steps = (
        config['inference_steps'] if inference_steps is None else inference_steps
    )
    if not np.isfinite(guidance_lambda) or guidance_lambda < 0:
        raise ValueError("guidance_lambda must be a finite, non-negative number.")
    if seed < 0:
        raise ValueError("seed must be non-negative.")
    timestep_indices = get_respaced_timesteps(
        TRAINING_TIMESTEPS, inference_steps
    )
    results_metadata = {
        'dataset': dataset_name,
        'guidance_lambda': guidance_lambda,
        'training_timesteps': TRAINING_TIMESTEPS,
        'inference_steps': inference_steps,
        'sampling_timestep_indices': timestep_indices,
        'seed': seed,
        'vae_checkpoint_path': config['vae_checkpoint_path'],
        'diffusion_model_path': config['diffusion_model_path']
    }
    if output_file is None:
        save_path = Path('results/diffusion_sweeps') / (
            f"{dataset_name}_lambda{guidance_lambda:g}_steps{inference_steps}_seed{seed}.pkl"
        )
    else:
        save_path = Path(output_file)
    if baseline_results_path is not None and Path(baseline_results_path).resolve() == save_path.resolve():
        raise ValueError("output_file must not overwrite baseline_results_path.")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    
    print(f"Starting embedding diffusion evaluation for {dataset_name} dataset...")
    print(f"Test data path: {config['test_data_path']}")
    print(f"VAE checkpoint path: {config['vae_checkpoint_path']}")
    print(f"Diffusion model path: {config['diffusion_model_path']}")
    print(f"User history dimension: {config['user_history_dim']}")
    print(f"Training timesteps: {TRAINING_TIMESTEPS}")
    print(f"Inference steps: {inference_steps}")
    print(f"Guidance lambda: {guidance_lambda}")
    print(f"Random seed: {seed}")
    
    # === Load test data ===
    test_users, user_indices = load_test_users(config['test_data_path'], config['user_history_dim'])
    if num_users is not None:
        test_users = test_users[:num_users]
        user_indices = user_indices[:num_users]
    baseline_results = None
    if baseline_results_path is not None:
        baseline_results = load_evaluation_results(baseline_results_path)
        if not np.array_equal(user_indices, baseline_results['user_ids']):
            raise ValueError(
                "Paired comparison requires the exact same users in the same order. "
                "Use the same dataset and --num-users value for both runs."
            )
        for key in (
            'dataset',
            'vae_checkpoint_path',
            'diffusion_model_path',
            'training_timesteps',
            'seed'
        ):
            if baseline_results.get(key) != results_metadata[key]:
                raise ValueError(
                    f"Paired comparison requires matching {key}; rerun the baseline "
                    "with this evaluator if its metadata is missing."
                )
    
    print(f"Loaded {len(test_users)} test users")
    
    # === Load models ===
    # Load trained VAE recommender
    vae = VAE(VAE_config, device=DEVICE, num_items=config['user_history_dim']).to(DEVICE)
    vae.load_state_dict(torch.load(config['vae_checkpoint_path'], map_location=DEVICE))
    vae.eval()
    for param in vae.parameters():
        param.requires_grad = False
    
    # Load trained diffusion model
    diffusion = create_diffusion_model(config['model_type'], config['model_config'])
    diffusion.load_state_dict(torch.load(config['diffusion_model_path'], map_location=DEVICE))
    diffusion.eval()
    
    # Keep the trained schedule fixed; inference_steps only controls timestep respacing.
    betas = torch.linspace(
        1e-4, 0.02, TRAINING_TIMESTEPS, device=DEVICE
    )
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    
    # Initialize metric arrays
    users_DEL = np.zeros(NUM_BINS + 1)
    users_INS = np.zeros(NUM_BINS + 1)
    NDCG = np.zeros(NUM_BINS + 1)
    POS_at_1 = np.zeros(NUM_BINS + 1)
    POS_at_5 = np.zeros(NUM_BINS + 1)
    POS_at_10 = np.zeros(NUM_BINS + 1)
    POS_at_20 = np.zeros(NUM_BINS + 1)
    POS_at_50 = np.zeros(NUM_BINS + 1)
    POS_at_100 = np.zeros(NUM_BINS + 1)
    NEG_at_1 = np.zeros(NUM_BINS + 1)
    NEG_at_5 = np.zeros(NUM_BINS + 1)
    NEG_at_10 = np.zeros(NUM_BINS + 1)
    NEG_at_20 = np.zeros(NUM_BINS + 1)
    NEG_at_50 = np.zeros(NUM_BINS + 1)
    NEG_at_100 = np.zeros(NUM_BINS + 1)

    # Store per-user metrics for mean+-std reporting and statistical tests
    per_user_metrics_lists = {metric_name: [] for metric_name in METRIC_NAMES}
    
    print(f"Starting evaluation on {len(test_users)} test users...")
    
    for idx, user_vec in enumerate(test_users):
        if idx % 100 == 0:
            print(f"Processing user {idx}/{len(test_users)}")
        
        user_tensor = torch.tensor(user_vec, dtype=torch.float32, device=DEVICE)
        orig_emb = get_embedding(user_tensor.unsqueeze(0), vae).squeeze(0)
        
        # Get the recommended item for this user
        with torch.no_grad():
            scores = vae(user_tensor.unsqueeze(0)).squeeze(0)
            scores[user_tensor > 0] = float('-inf')  # Mask out items user already has
            item_id = torch.argmax(scores).item()
        orig_top1 = item_id
        
        # Generate counterfactual embedding
        cf_emb = sample_counterfactual_integrated_guidance(
            orig_emb,
            user_tensor,
            vae,
            diffusion,
            guidance_lambda,
            timestep_indices,
            alphas_cumprod
        )
        
        # Decode counterfactual embedding to get importance scores
        cf_preferences = decode_embedding(cf_emb, vae)
        user_items = torch.where(user_tensor == 1)[0]
        user_hist_size = len(user_items)
        if user_hist_size > 0:
            item_scores = cf_preferences[user_items]
            sorted_indices = torch.argsort(item_scores, descending=True)
            sorted_items = user_items[sorted_indices]
            # Remove top 10% most important items for reporting
            num_remove = max(1, user_hist_size // 10)
            items_removed = sorted_items[:num_remove].cpu().numpy().tolist()
            # Create masked profile by removing these items
            masked_profile = user_tensor.clone()
            masked_profile[items_removed] = 0
            # Get new top-1 after removal
            with torch.no_grad():
                scores_masked = vae(masked_profile.unsqueeze(0)).squeeze(0)
                scores_masked[masked_profile > 0] = float('-inf')
                new_top1 = torch.argmax(scores_masked).item()
        else:
            items_removed = []
            new_top1 = orig_top1
        if new_top1 == orig_top1:
            print(f"User {idx}: orig_top1={orig_top1}, new_top1={new_top1}, items_removed={items_removed}, user_hist_len={user_hist_size}")
        else:
            print(f"successful the user history is {user_hist_size}")
        
        # Calculate metrics for this user
        res = single_user_metrics_embedding_diffusion(user_vec, user_tensor, item_id, cf_emb, vae, vae, config['user_history_dim'])
        
        # Accumulate metrics
        users_DEL += res[0]
        users_INS += res[1]
        NDCG += res[2]
        POS_at_1 += res[3]
        POS_at_5 += res[4]
        POS_at_10 += res[5]
        POS_at_20 += res[6]
        POS_at_50 += res[7]
        POS_at_100 += res[8]
        NEG_at_1 += res[9]
        NEG_at_5 += res[10]
        NEG_at_10 += res[11]
        NEG_at_20 += res[12]
        NEG_at_50 += res[13]
        NEG_at_100 += res[14]

        for metric_idx, metric_name in enumerate(METRIC_NAMES):
            per_user_metrics_lists[metric_name].append(res[metric_idx])

    per_user_metrics = {
        metric_name: np.stack(metric_values, axis=0)
        for metric_name, metric_values in per_user_metrics_lists.items()
    }

    means_by_bin, stds_by_bin = compute_mean_std_from_per_user(per_user_metrics)
    
    # Calculate averages
    num_users = len(test_users)
    print(f"\n=== Embedding Diffusion Evaluation Results ===")
    print(f"Number of users evaluated: {num_users}")
    print(f"Dataset: {dataset_name.upper()}, Recommender: VAE")
    print(f"\nAverage Metrics:")
    print(f"DEL: {np.mean(users_DEL)/num_users:.4f}")
    print(f"INS: {np.mean(users_INS)/num_users:.4f}")
    print(f"NDCG: {np.mean(NDCG)/num_users:.4f}")
    print(f"POS@1: {np.mean(POS_at_1)/num_users:.4f}")
    print(f"POS@5: {np.mean(POS_at_5)/num_users:.4f}")
    print(f"POS@10: {np.mean(POS_at_10)/num_users:.4f}")
    print(f"POS@20: {np.mean(POS_at_20)/num_users:.4f}")
    print(f"POS@50: {np.mean(POS_at_50)/num_users:.4f}")
    print(f"POS@100: {np.mean(POS_at_100)/num_users:.4f}")
    print(f"NEG@1: {np.mean(NEG_at_1)/num_users:.4f}")
    print(f"NEG@5: {np.mean(NEG_at_5)/num_users:.4f}")
    print(f"NEG@10: {np.mean(NEG_at_10)/num_users:.4f}")
    print(f"NEG@20: {np.mean(NEG_at_20)/num_users:.4f}")
    print(f"NEG@50: {np.mean(NEG_at_50)/num_users:.4f}")
    print(f"NEG@100: {np.mean(NEG_at_100)/num_users:.4f}")

    print(f"\nMean +- Std (overall across bins, computed on per-user averages):")
    for metric_name in METRIC_NAMES:
        user_overall = np.mean(per_user_metrics[metric_name], axis=1)
        mean_overall = float(np.mean(user_overall))
        std_overall = float(np.std(user_overall, ddof=1)) if len(user_overall) > 1 else 0.0
        print(f"{metric_name}: {mean_overall:.4f} +- {std_overall:.4f}")

    statistical_tests = None
    if baseline_results is not None:
        print(f"\nComparing against baseline results from: {baseline_results_path}")
        statistical_tests = compute_paired_ttest(
            per_user_metrics, baseline_results['per_user_metrics']
        )
        print("Paired t-test summary (overall across bins):")
        for metric_name in METRIC_NAMES:
            if metric_name in statistical_tests:
                p_overall = statistical_tests[metric_name]['p_value_overall']
                mean_diff_overall = statistical_tests[metric_name]['mean_diff_overall']
                cohen_d_overall = statistical_tests[metric_name]['cohen_d_overall']
                print(
                    f"{metric_name}: p={p_overall:.3e}, "
                    f"mean_diff={mean_diff_overall:.6f}, cohen_d={cohen_d_overall:.4f}"
                )
    
    # Save results
    results = {
        'DEL': users_DEL / num_users,
        'INS': users_INS / num_users,
        'NDCG': NDCG / num_users,
        'POS_at_1': POS_at_1 / num_users,
        'POS_at_5': POS_at_5 / num_users,
        'POS_at_10': POS_at_10 / num_users,
        'POS_at_20': POS_at_20 / num_users,
        'POS_at_50': POS_at_50 / num_users,
        'POS_at_100': POS_at_100 / num_users,
        'NEG_at_1': NEG_at_1 / num_users,
        'NEG_at_5': NEG_at_5 / num_users,
        'NEG_at_10': NEG_at_10 / num_users,
        'NEG_at_20': NEG_at_20 / num_users,
        'NEG_at_50': NEG_at_50 / num_users,
        'NEG_at_100': NEG_at_100 / num_users,
        'per_user_metrics': per_user_metrics,
        'user_ids': user_indices,
        **results_metadata,
        'mean_by_bin': means_by_bin,
        'std_by_bin': stds_by_bin,
        'statistical_tests': statistical_tests,
        'statistical_test_name': "paired_ttest_rel" if statistical_tests is not None else None,
        'baseline_results_path': baseline_results_path
    }
    
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    
    with open(save_path, 'wb') as f:
        pickle.dump(results, f)
    print(f"\nResults saved to: {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Evaluate embedding diffusion for different datasets')
    parser.add_argument('--dataset', type=str, default='ml1m', 
                       choices=['ml1m', 'pinterest', 'yahoo'],
                       help='Dataset to evaluate (default: ml1m)')
    parser.add_argument('--num_users', type=int, default=None,
                       help='Number of users to evaluate (default: all users)')
    parser.add_argument('--baseline_results_path', type=str, default=None,
                       help='Optional path to aligned baseline results for paired t-tests')
    parser.add_argument('--output_file', type=str, default=None,
                       help='Optional custom output file path (default: unique dataset/parameter/seed path under results/diffusion_sweeps)')
    parser.add_argument('--guidance-lambda', type=float, default=None,
                       help='Guidance strength (default: dataset configuration)')
    parser.add_argument('--inference-steps', type=int, default=None,
                       help=f'Number of respaced sampling steps (1-{TRAINING_TIMESTEPS}; default: dataset configuration)')
    parser.add_argument('--seed', type=int, default=0,
                       help='Random seed for reproducible sampling (default: 0)')
    
    args = parser.parse_args()
    
    # Evaluate embedding diffusion for the specified dataset
    evaluate_embedding_diffusion(
        args.dataset,
        num_users=args.num_users,
        baseline_results_path=args.baseline_results_path,
        output_file=args.output_file,
        guidance_lambda=args.guidance_lambda,
        inference_steps=args.inference_steps,
        seed=args.seed
    )