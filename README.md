# DiceRec
Guided Denoising Diffusion Probabilistic models for Counterfactual Explanation for Recommender Systems

## Fast guided diffusion sampling

The evaluation scripts support guided DDIM sampling to reduce the number of
reverse-model evaluations without retraining the diffusion network. DDIM with
10 steps is the default; choose 5 or another valid value to trade inference
time against explanation quality. The existing stochastic, full-step DDPM
sampler remains available as a comparison baseline.

```bash
python src/DiceRec/experiments.py --dataset ml1m --sampling_method ddim --sampling_steps 5
python src/DiceRec/experiments.py --dataset ml1m --sampling_method ddpm
python src/DiceRec/eval_embedding_diffusion.py --dataset ml1m --sampling_method ddim --sampling_steps 10
```

Both evaluation scripts also accept `--sampling_method` (`ddim` or `ddpm`) and
`--sampling_steps` (DDIM only). Results include the selected method and
effective step count in their `sampling_config` metadata.

### Comparing evaluation results

After running evaluations with matching datasets and user counts, plot the
per-bin NDCG, POS@1, POS@5, and POS@10 curves with standard-deviation bands:

```bash
python3 src/DiceRec/compare_diffusion_results.py \
  --ddpm results/diffusion_sweeps/ml1m_ddpm_100.pkl \
  --ddim results/diffusion_sweeps/ml1m_ddim10_100.pkl
```

The plot is saved to
`results/diffusion_sweeps/diffusion_comparison.png` by default.

### Sampling assumptions

- The beta schedule uses the 1,000 training timesteps and endpoints from
  `train_diffusion.py`; DDIM selects strided indices from that schedule and
  passes the original training timestep indices to the trained model.
- The sampler retains the current initialization from the user's encoded
  embedding. This is an adapted guided-DDIM trajectory, not standard DDIM
  generation initialized from terminal Gaussian noise.
- Guided noise applies `guidance_lambda` once, as in the DDIM equation. The
  earlier sampler effectively applied it twice. Consequently, results are not
  directly comparable to runs made with the earlier guidance scaling.
- DDIM uses deterministic updates (`eta = 0`); DDPM retains stochastic noise
  at its reverse steps. Deterministic updates provide reproducibility for a
  fixed input and model, but quality and latency still need to be measured.
- The number of model calls is reduced to the configured DDIM step count, but
  no specific wall-clock speedup is promised without benchmarking on the
  target hardware.


mkdir -p results/diffusion_sweeps

# Full-step stochastic DDPM baseline
python3 src/DiceRec/eval_embedding_diffusion.py \
  --dataset ml1m \
  --num_users 100 \
  --sampling_method ddpm \
  --output_file results/diffusion_sweeps/ml1m_ddpm_100.pkl

# Deterministic DDIM with 10 steps, compared to DDPM
python3 src/DiceRec/eval_embedding_diffusion.py \
  --dataset ml1m \
  --num_users 100 \
  --sampling_method ddim \
  --sampling_steps 10 \
  --baseline_results_path results/diffusion_sweeps/ml1m_ddpm_100.pkl \
  --output_file results/diffusion_sweeps/ml1m_ddim10_100.pkl

# Optional: compare 5-step DDIM to the same DDPM baseline
python3 src/DiceRec/eval_embedding_diffusion.py \
  --dataset ml1m \
  --num_users 100 \
  --sampling_method ddim \
  --sampling_steps 5 \
  --baseline_results_path results/diffusion_sweeps/ml1m_ddpm_100.pkl \
  --output_file results/diffusion_sweeps/ml1m_ddim5_100.pkl