import argparse
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


POS_METRICS = [
    'POS_at_1',
    'POS_at_5',
    'POS_at_10',
    'POS_at_20',
    'POS_at_50',
    'POS_at_100'
]
METRIC_GROUPS = {
    'pos': (POS_METRICS, 'POS at different cutoffs'),
    'ndcg': (['NDCG'], 'NDCG')
}


def metric_label(metric):
    return metric.replace('POS_at_', 'POS@')


def load_sweep_results(results_dir, dataset, seed):
    results = []
    for result_path in sorted(Path(results_dir).glob('*.pkl')):
        with result_path.open('rb') as result_file:
            result = pickle.load(result_file)
        if result.get('dataset') != dataset or result.get('seed') != seed:
            continue
        if 'per_user_metrics' not in result:
            raise ValueError(f"{result_path} has no per-user metrics.")

        row = {
            'file': str(result_path),
            'guidance_lambda': float(result['guidance_lambda']),
            'inference_steps': int(result['inference_steps'])
        }
        for metric in ['NDCG', *POS_METRICS]:
            if metric not in result['per_user_metrics']:
                continue
            per_user = np.asarray(result['per_user_metrics'][metric], dtype=float)
            if per_user.ndim != 2 or per_user.shape[0] == 0:
                raise ValueError(f"{result_path} has invalid per-user data for {metric}.")
            per_user_average = np.nanmean(per_user, axis=1)
            row[f'{metric}_mean'] = float(np.nanmean(per_user_average))
            row[f'{metric}_std'] = (
                float(np.nanstd(per_user_average, ddof=1))
                if len(per_user_average) > 1
                else 0.0
            )
        results.append(row)

    if not results:
        raise FileNotFoundError(
            f"No matching result files for dataset={dataset!r}, seed={seed} "
            f"in {results_dir}."
        )
    return pd.DataFrame(results).sort_values(
        ['guidance_lambda', 'inference_steps']
    )


def plot_sweep(results, output_dir, dataset, seed):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_dir / f'{dataset}_seed{seed}_summary.csv', index=False)

    generated_paths = []
    for group_name, (metrics, group_title) in METRIC_GROUPS.items():
        available_metrics = [
            metric for metric in metrics
            if f'{metric}_mean' in results.columns
        ]
        if not available_metrics:
            raise ValueError(f"No {group_title} metrics found in the sweep results.")

        ncols = 3 if group_name == 'pos' else 1
        nrows = int(np.ceil(len(available_metrics) / ncols))
        fig, axes = plt.subplots(
            nrows, ncols,
            figsize=(5 * ncols, 4.2 * nrows),
            squeeze=False
        )
        for ax, metric in zip(axes.flat, available_metrics):
            table = results.pivot(
                index='guidance_lambda',
                columns='inference_steps',
                values=f'{metric}_mean'
            ).sort_index().sort_index(axis=1)
            sns.heatmap(
                table,
                annot=True,
                fmt='.3f',
                cmap='viridis',
                vmin=0,
                vmax=1,
                ax=ax,
                cbar_kws={'label': 'Mean across users and removal bins'}
            )
            ax.set_title(metric_label(metric))
            ax.set_xlabel('Inference steps')
            ax.set_ylabel('Guidance strength (lambda)')
        for ax in list(axes.flat)[len(available_metrics):]:
            ax.set_visible(False)
        fig.suptitle(f'{dataset.upper()} {group_title} by lambda and inference steps (seed {seed})')
        fig.tight_layout()
        heatmap_path = output_dir / f'{dataset}_seed{seed}_{group_name}_heatmaps.png'
        fig.savefig(heatmap_path, dpi=200, bbox_inches='tight')
        plt.close(fig)
        generated_paths.append(('Heatmaps', heatmap_path))

        line_fig, line_axes = plt.subplots(
            nrows, ncols,
            figsize=(5 * ncols, 4.2 * nrows),
            squeeze=False
        )
        for ax, metric in zip(line_axes.flat, available_metrics):
            for guidance_lambda, group in results.groupby('guidance_lambda'):
                group = group.sort_values('inference_steps')
                ax.errorbar(
                    group['inference_steps'],
                    group[f'{metric}_mean'],
                    yerr=group[f'{metric}_std'],
                    marker='o',
                    capsize=3,
                    label=f'lambda={guidance_lambda:g}'
                )
            ax.set_title(metric_label(metric))
            ax.set_xlabel('Inference steps')
            ax.set_ylabel('Mean across users and removal bins')
            ax.grid(True, alpha=0.3)
        for ax in list(line_axes.flat)[len(available_metrics):]:
            ax.set_visible(False)
        line_axes.flat[0].legend(title='Guidance strength')
        line_fig.suptitle(f'{dataset.upper()} {group_title} vs. inference steps (seed {seed})')
        line_fig.tight_layout()
        curves_path = output_dir / f'{dataset}_seed{seed}_{group_name}_curves.png'
        line_fig.savefig(curves_path, dpi=200, bbox_inches='tight')
        plt.close(line_fig)
        generated_paths.append(('Curves', curves_path))

    print(f"Summary CSV: {output_dir / f'{dataset}_seed{seed}_summary.csv'}")
    for label, path in generated_paths:
        print(f"{label}: {path}")


def main():
    parser = argparse.ArgumentParser(
        description='Visualize DiceRec guidance-strength and inference-step sweeps.'
    )
    parser.add_argument('--dataset', choices=['ml1m', 'pinterest', 'yahoo'], default='ml1m')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--results-dir', default='results/diffusion_sweeps/ml1m_users100_seed0')
    parser.add_argument('--output-dir', default='results/hpo_visualizations')
    args = parser.parse_args()

    results = load_sweep_results(args.results_dir, args.dataset, args.seed)
    plot_sweep(results, args.output_dir, args.dataset, args.seed)


if __name__ == '__main__':
    main()
