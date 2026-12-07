# DiceRec
Guided Denoising Diffusion Probabilistic models for Counterfactual Explanation for Recommender Systems



## Folders

* **benchmarks**: contains the code and results of computational efficiency analysis.
* **src**: contains several code files:
  - ContinousDiff - Main implementation files for DiceRec.
  - LXR - Implementation of the baselines.
  - Diffusion - implementation of the discrete optimization of the diffusion model.
* **results** 
- contains 3 folders each for the full results and visualizations of the 3 datasets.

## Reproducibility and Commands

Below are the commands to set up the environment and reproduce the main results. Paths assume running from the repository root (`/home/amir.reza/counterfactual/DiffExplainer4RS`).

### Environment setup

```bash
# Create and activate a virtual environment (Python 3.10+ recommended)
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements_clean.txt
```

### Training the diffusion model (embeddings)

Train a diffusion model on precomputed user embeddings for a dataset.

```bash
# dataset_name ∈ {ml1m, pinterest, yahoo} (default: ml1m)
python src/ContinousDiff/train_diffusion.py --dataset <dataset_name>
```

Defaults (per dataset) for input embeddings and checkpoint paths are defined inside the script.

### Counterfactual generation with diffusion

Generate counterfactual user embeddings and basic statistics for a subset of users.

```bash
# dataset_name ∈ {ml1m, pinterest, yahoo}; num_users default: 10
python src/ContinousDiff/sample_counterfactual.py --dataset <dataset_name> --num_users 50
```

Outputs are written as JSON (e.g., `counterfactual_results_<dataset_name>.json`).

Prerequisites (paths defined inside the script for each dataset):
- Precomputed embeddings in `checkpoints/embeddings/*.npy`
- Trained diffusion checkpoints in `checkpoints/diffusionModels/*.pth`
- Trained VAE checkpoint in `checkpoints/recommenders/VAE/*.pt`

### Embedding-diffusion evaluation (metric curves over removal steps)

Run the integrated-guidance evaluation that computes DEL/INS/NDCG and POS/NEG metrics over 10% removal steps.

```bash
# dataset_name ∈ {ml1m, pinterest, yahoo}; num_users optional
python src/DiceRec/eval_embedding_diffusion.py --dataset <dataset_name> --num_users 100
```

By default, results are written to a parameter-specific file under `results/diffusion_sweeps/`. Use `--output_file` to choose another path.

Note: Ensure the dataset CSVs exist under `datasets/lxr-CE/<Dataset>/test_data_<Dataset>.csv` and model checkpoints exist under `checkpoints/...` as configured in the script.

```

### Notes
- Replace paths/checkpoints with your actual files if names differ.
- GPU is automatically used if available; otherwise CPU.
- For large models, consider enabling mixed precision and gradient checkpointing where relevant. 

### Guidance and inference-step impact analysis

The evaluator keeps the trained 1000-step noise schedule fixed and respaces it to the requested number of inference steps. This makes `--inference-steps` an inference-cost/quality setting, not a new training horizon. Guidance strength is applied once to the preference gradient.

Run each parameter combination to a unique output file, using the same dataset, user count, checkpoint files, and seed:

```bash
python src/DiceRec/eval_embedding_diffusion.py \
  --dataset ml1m \
  --num_users 100 \
  --guidance-lambda 1.0 \
  --inference-steps 50 \
  --seed 0 \
  --output_file results/hparam/ml1m_lambda1.0_steps50_seed0.pkl
```

For a paired comparison against a baseline run, pass its result file with `--baseline_results_path`. The evaluator checks that user IDs, dataset, and model checkpoints match, and stores per-user metrics, parameter values, selected training timesteps, and paired-test results. Use the same `--num_users` and `--seed` for every run. Results directories are created automatically.

Visualize a completed grid search with:

```bash
python src/DiceRec/visualize_hpo.py --dataset ml1m --seed 0
```

This writes separate POS and NDCG figures under `results/hpo_visualizations/`: POS@1/5/10/20/50/100 heatmaps and curves, plus dedicated NDCG heatmap and curves. Values average over users and removal bins; curve error bars show standard deviation across per-user averages. A summary CSV is also written. Override `--results-dir` or `--output-dir` if your files are elsewhere.

Run the full 6-by-6 grid (36 evaluations including the λ=3, T=50 baseline) with:

```bash
bash scripts/run_hpo.sh ml1m 100 0
```

Arguments are dataset, number of users (`all` for the full dataset), and seed; defaults are `ml1m`, `100`, and `0`. The script saves results in a dataset/user-count/seed-specific directory and prints the matching visualization command when complete. It stops on the first failed evaluation. Activate the DiceRec environment before running, or set `PYTHON=/path/to/python`.