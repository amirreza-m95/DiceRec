"""
Extract embeddings from standalone autoencoder for model-agnostic DiceRec.

This script is recommender-agnostic - it extracts embeddings from the standalone
autoencoder, which can then be used with any recommender system.
"""

import torch
import numpy as np
import pandas as pd
from pathlib import Path
import sys
import os
import argparse

# Add current directory to path
sys.path.append(os.path.dirname(__file__))
from autoencoder import Autoencoder, VariationalAutoencoder

# === DATASET CONFIGURATIONS ===
DATASET_CONFIGS = {
    'ml1m': {
        'data_path': 'datasets/lxr-CE/ML1M/train_data_ML1M.csv',
        'autoencoder_path': 'checkpoints/autoencoders/autoencoder_ml1m_best.pt',
        'embedding_save_path': 'checkpoints/embeddings/user_embeddings_ml1m.npy',
        'num_items': 3381
    },
    'pinterest': {
        'data_path': 'datasets/lxr-CE/Pinterest/train_data_Pinterest.csv',
        'autoencoder_path': 'checkpoints/autoencoders/autoencoder_pinterest_best.pt',
        'embedding_save_path': 'checkpoints/embeddings/user_embeddings_pinterest.npy',
        'num_items': 9362
    },
    'yahoo': {
        'data_path': 'datasets/lxr-CE/Yahoo/train_data_Yahoo.csv',
        'autoencoder_path': 'checkpoints/autoencoders/autoencoder_yahoo_best.pt',
        'embedding_save_path': 'checkpoints/embeddings/user_embeddings_yahoo.npy',
        'num_items': 4604
    }
}

# === GLOBAL CONFIGURATION ===
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
LATENT_DIM = 256
HIDDEN_DIMS = [256, 256]
DROPOUT = 0.5
USE_VAE = False  # Set to True if the autoencoder was trained as VAE


def load_user_histories(data_path):
    """
    Load user histories from CSV file.

    Args:
        data_path: Path to CSV file
    Returns:
        np.ndarray of shape (num_users, num_items)
    """
    df = pd.read_csv(data_path, index_col=0)
    if 'user_id' in df.columns:
        df = df.drop(columns=['user_id'])
    data = df.values.astype(np.float32)
    return data


def load_autoencoder(checkpoint_path, num_items, use_vae=False, device=DEVICE):
    """
    Load trained autoencoder from checkpoint.

    Args:
        checkpoint_path: Path to .pt file
        num_items: Number of items in the dataset
        use_vae: Whether the model is a VAE
        device: torch.device
    Returns:
        Autoencoder model (eval mode, frozen)
    """
    if use_vae:
        model = VariationalAutoencoder(
            num_items=num_items,
            latent_dim=LATENT_DIM,
            hidden_dims=HIDDEN_DIMS,
            dropout=DROPOUT,
            device=device
        ).to(device)
    else:
        model = Autoencoder(
            num_items=num_items,
            latent_dim=LATENT_DIM,
            hidden_dims=HIDDEN_DIMS,
            dropout=DROPOUT,
            device=device
        ).to(device)

    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    return model


def extract_embeddings(dataset_name, use_vae=False):
    """
    Extract embeddings from autoencoder for a specific dataset.

    Args:
        dataset_name: Name of the dataset ('ml1m', 'pinterest', or 'yahoo')
        use_vae: Whether the autoencoder was trained as VAE
    """
    if dataset_name not in DATASET_CONFIGS:
        raise ValueError(f"Dataset '{dataset_name}' not supported. Available: {list(DATASET_CONFIGS.keys())}")

    config = DATASET_CONFIGS[dataset_name]

    print("=" * 80)
    print(f"Extracting embeddings for {dataset_name.upper()} dataset")
    print("=" * 80)
    print(f"Data path: {config['data_path']}")
    print(f"Autoencoder path: {config['autoencoder_path']}")
    print(f"Embedding save path: {config['embedding_save_path']}")
    print(f"Number of items: {config['num_items']}")
    print(f"Model type: {'VAE' if use_vae else 'Autoencoder'}")
    print(f"Device: {DEVICE}")
    print("=" * 80)

    # Load user histories
    print("\nLoading user interaction data...")
    data = load_user_histories(config['data_path'])
    print(f"Loaded {data.shape[0]} users with {data.shape[1]} items")

    # Load trained autoencoder
    print(f"\nLoading trained {'VAE' if use_vae else 'autoencoder'}...")
    autoencoder = load_autoencoder(
        config['autoencoder_path'],
        config['num_items'],
        use_vae=use_vae,
        device=DEVICE
    )
    print("Model loaded successfully")

    # Extract embeddings in batches
    print("\nExtracting embeddings...")
    embeddings = []
    batch_size = 256

    with torch.no_grad():
        for i in range(0, data.shape[0], batch_size):
            batch = torch.FloatTensor(data[i:i+batch_size]).to(DEVICE)
            batch_embeddings = autoencoder.encode(batch)
            embeddings.append(batch_embeddings.cpu().numpy())

            if (i // batch_size + 1) % 10 == 0:
                print(f"  Processed {i + batch.shape[0]}/{data.shape[0]} users...")

    embeddings = np.concatenate(embeddings, axis=0)

    # Create save directory if needed
    save_dir = Path(config['embedding_save_path']).parent
    save_dir.mkdir(parents=True, exist_ok=True)

    # Save embeddings
    np.save(config['embedding_save_path'], embeddings)

    print("\n" + "=" * 80)
    print(f"✓ Saved {embeddings.shape[0]} user embeddings to {config['embedding_save_path']}")
    print(f"✓ Embedding shape: {embeddings.shape}")
    print(f"✓ Embedding statistics:")
    print(f"    Mean: {embeddings.mean():.4f}")
    print(f"    Std: {embeddings.std():.4f}")
    print(f"    Min: {embeddings.min():.4f}")
    print(f"    Max: {embeddings.max():.4f}")
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Extract embeddings from autoencoder')
    parser.add_argument('--dataset', type=str, default='ml1m',
                       choices=['ml1m', 'pinterest', 'yahoo'],
                       help='Dataset to extract embeddings for (default: ml1m)')
    parser.add_argument('--use_vae', action='store_true',
                       help='Set if the autoencoder was trained as VAE')
    parser.add_argument('--latent_dim', type=int, default=256,
                       help='Latent dimension (must match training, default: 256)')

    args = parser.parse_args()

    # Update global config
    LATENT_DIM = args.latent_dim
    USE_VAE = args.use_vae

    # Extract embeddings
    extract_embeddings(args.dataset, use_vae=args.use_vae)
