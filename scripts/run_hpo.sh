#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

DATASET="${1:-ml1m}"
NUM_USERS="${2:-100}"
SEED="${3:-0}"
PYTHON_BIN="${PYTHON:-python}"

case "$DATASET" in
    ml1m|pinterest|yahoo) ;;
    *)
        echo "Error: dataset must be ml1m, pinterest, or yahoo." >&2
        exit 2
        ;;
esac

if [[ "$NUM_USERS" != "all" && ! "$NUM_USERS" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: num_users must be a positive integer or 'all'." >&2
    exit 2
fi

if [[ ! "$SEED" =~ ^[0-9]+$ ]]; then
    echo "Error: seed must be a non-negative integer." >&2
    exit 2
fi

USER_TAG="$NUM_USERS"
USER_ARGS=(--num_users "$NUM_USERS")
if [[ "$NUM_USERS" == "all" ]]; then
    USER_TAG="all"
    USER_ARGS=()
fi

RESULTS_DIR="results/diffusion_sweeps/${DATASET}_users${USER_TAG}_seed${SEED}"
BASELINE="${RESULTS_DIR}/${DATASET}_users${USER_TAG}_lambda3_steps50_seed${SEED}.pkl"
mkdir -p "$RESULTS_DIR"

run_evaluation() {
    local guidance_lambda="$1"
    local inference_steps="$2"
    local output_file="${RESULTS_DIR}/${DATASET}_users${USER_TAG}_lambda${guidance_lambda}_steps${inference_steps}_seed${SEED}.pkl"
    local command=(
        "$PYTHON_BIN"
        src/DiceRec/eval_embedding_diffusion.py
        --dataset "$DATASET"
        "${USER_ARGS[@]}"
        --guidance-lambda "$guidance_lambda"
        --inference-steps "$inference_steps"
        --seed "$SEED"
        --output_file "$output_file"
    )

    if [[ "$guidance_lambda" != "3" || "$inference_steps" != "50" ]]; then
        command+=(--baseline_results_path "$BASELINE")
    fi

    printf '\nRunning lambda=%s, inference_steps=%s\n' "$guidance_lambda" "$inference_steps"
    "${command[@]}"
}

echo "Running baseline first: dataset=$DATASET users=$USER_TAG seed=$SEED"
run_evaluation 3 50

# GUIDANCE_VALUES=(0 0.5 1 2 3 4)
GUIDANCE_VALUES=(5 6 7 8 9 10 20 30)
# INFERENCE_STEPS=(25 50 100 250 500 1000)
INFERENCE_STEPS=(5 10 15 20)
for guidance_lambda in "${GUIDANCE_VALUES[@]}"; do
    for inference_steps in "${INFERENCE_STEPS[@]}"; do
        if [[ "$guidance_lambda" == "3" && "$inference_steps" == "50" ]]; then
            continue
        fi
        run_evaluation "$guidance_lambda" "$inference_steps"
    done
done

echo
echo "HPO sweep complete. Results: $RESULTS_DIR"
echo "Visualize with:"
echo "$PYTHON_BIN src/DiceRec/visualize_hpo.py --dataset $DATASET --seed $SEED --results-dir $RESULTS_DIR --output-dir results/hpo_visualizations/${DATASET}_users${USER_TAG}_seed${SEED}"
