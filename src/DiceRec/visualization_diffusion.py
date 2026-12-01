import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import re
import seaborn as sns
from pathlib import Path
import pickle
import argparse

# Set style for better-looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class DiffusionResultsVisualizer:
    def __init__(self):
        self.methods = ['diffusion']
        self.colors = {
            'diffusion': '#ff7f0e'
        }
        self.metrics = ['DEL', 'INS', 'NDCG-P', 'POS_at_1', 'POS_at_3', 'POS_at_5', 'POS_at_10', 
                       'NEG_at_1', 'NEG_at_3', 'NEG_at_5', 'NEG_at_10']
        
    def parse_diffusion_slurm_file(self, file_path):
        """Parse diffusion metrics from slurm output file"""
        results = {}
        
        with open(file_path, 'r') as f:
            content = f.read()
            
        # Extract metrics from the diffusion section
        metrics_data = self._extract_diffusion_metrics(content)
        if metrics_data:
            results['diffusion'] = metrics_data
                
        return results
    
    def _extract_diffusion_metrics(self, content):
        """Extract metrics data from diffusion results section"""
        metrics_data = {}
        
        # Find the "Average Metrics at Key Steps" section
        steps_match = re.search(r'Average Metrics at Key Steps:(.*?)(?=\n\n|\Z)', 
                               content, re.DOTALL)
        if not steps_match:
            return None
            
        steps_content = steps_match.group(1)
        
        # Parse each step
        step_matches = re.findall(r'Step (\d+) \(remove \d+ items\):(.*?)(?=Step \d+|\Z)', 
                                 steps_content, re.DOTALL)
        
        for step_num, step_content in step_matches:
            step_num = int(step_num)
            
            # Extract metric values
            del_match = re.search(r'DEL: ([\d.]+)', step_content)
            ins_match = re.search(r'INS: ([\d.]+)', step_content)
            ndcg_match = re.search(r'NDCG: ([\d.]+)', step_content)
            
            pos1_match = re.search(r'POS@1: ([\d.]+)', step_content)
            pos3_match = re.search(r'POS@3: ([\d.]+)', step_content)
            pos5_match = re.search(r'POS@5: ([\d.]+)', step_content)
            pos10_match = re.search(r'POS@10: ([\d.]+)', step_content)
            
            neg1_match = re.search(r'NEG@1: ([\d.]+)', step_content)
            neg3_match = re.search(r'NEG@3: ([\d.]+)', step_content)
            neg5_match = re.search(r'NEG@5: ([\d.]+)', step_content)
            neg10_match = re.search(r'NEG@10: ([\d.]+)', step_content)
            
            if step_num not in metrics_data:
                metrics_data[step_num] = {}
                
            if del_match:
                metrics_data[step_num]['DEL'] = float(del_match.group(1))
            if ins_match:
                metrics_data[step_num]['INS'] = float(ins_match.group(1))
            if ndcg_match:
                metrics_data[step_num]['NDCG-P'] = float(ndcg_match.group(1))
            if pos1_match:
                metrics_data[step_num]['POS@1'] = float(pos1_match.group(1))
            if pos3_match:
                metrics_data[step_num]['POS@3'] = float(pos3_match.group(1))
            if pos5_match:
                metrics_data[step_num]['POS@5'] = float(pos5_match.group(1))
            if pos10_match:
                metrics_data[step_num]['POS@10'] = float(pos10_match.group(1))
            if neg1_match:
                metrics_data[step_num]['NEG@1'] = float(neg1_match.group(1))
            if neg3_match:
                metrics_data[step_num]['NEG@3'] = float(neg3_match.group(1))
            if neg5_match:
                metrics_data[step_num]['NEG@5'] = float(neg5_match.group(1))
            if neg10_match:
                metrics_data[step_num]['NEG@10'] = float(neg10_match.group(1))
                
        return metrics_data

def combine_results(lxr_results, diffusion_results):
    """Combine results from both LXR and diffusion experiments"""
    combined_results = {}
    
    # Add LXR results
    for method, data in lxr_results.items():
        combined_results[method] = data
    
    # Add diffusion results
    for method, data in diffusion_results.items():
        combined_results[method] = data
    
    return combined_results

def get_method_display_name(method):
    """Get abbreviated display name for method"""
    method_abbreviations = {
        'jaccard': 'Jac.',
        'cosine': 'Cos.',
        'accent': 'ACC.',
        'diffusion': 'DiceRec',
        'lxr': 'LXR',
        'lime': 'LIME',
        'shap': 'SHAP'
    }
    return method_abbreviations.get(method.lower(), method.upper())

def get_metric_display_name(metric):
    """Get display name for metric"""
    metric_mapping = {
        'POS_at_1': 'POS@1',
        'POS_at_3': 'POS@3',
        'POS_at_5': 'POS@5',
        'POS_at_10': 'POS@10',
        'NEG_at_1': 'NEG@1',
        'NEG_at_3': 'NEG@3',
        'NEG_at_5': 'NEG@5',
        'NEG_at_10': 'NEG@10'
    }
    return metric_mapping.get(metric, metric)

def create_comprehensive_comparison(lxr_slurm_file, diffusion_slurm_file, output_dir='visualizations'):
    """Create comprehensive comparison between all methods"""
    Path(output_dir).mkdir(exist_ok=True)
    
    # Parse LXR results
    from visualization import ExplanationMethodVisualizer
    lxr_visualizer = ExplanationMethodVisualizer()
    lxr_results = lxr_visualizer.parse_slurm_file(lxr_slurm_file)
    
    # Parse diffusion results
    diffusion_visualizer = DiffusionResultsVisualizer()
    diffusion_results = diffusion_visualizer.parse_diffusion_slurm_file(diffusion_slurm_file)
    
    # Combine results
    combined_results = combine_results(lxr_results, diffusion_results)
    
    print(f"Combined results for methods: {list(combined_results.keys())}")
    
    # Create comprehensive visualizations
    create_all_visualizations(combined_results, output_dir)
    
    return combined_results

def create_all_visualizations(results, output_dir):
    """Create all types of visualizations"""
    
    # 1. Comprehensive line plots (split into three separate figures)
    create_comprehensive_line_plots_split(results, output_dir)
    
    # 2. Method comparison at specific steps
    create_step_comparison_plots_modified(results, output_dir)
    
    # 3. Performance heatmap
    create_performance_heatmap(results, output_dir)
    
    # 4. Radar charts (separate for POS and other metrics)
    create_radar_charts_separate(results, output_dir)
    
    # 5. Summary statistics
    create_summary_statistics(results, output_dir)
    
    print(f"All visualizations saved to {output_dir}/")

def create_comprehensive_line_plots_split(results, output_dir):
    """Create comprehensive line plots split into three separate figures: POS, NEG, and DEL/INS/NDCG-P"""
    colors = {
        'lxr': '#1f77b4',
        'diffusion': '#ff7f0e', 
        'lime': '#2ca02c',
        'jaccard': '#d62728',
        'cosine': '#9467bd',
        'shap': '#8c564b',
        'accent': '#e377c2'
    }
    
    # Plot 1: POS metrics (0-10)
    pos_metrics = ['POS@1', 'POS@3', 'POS@5', 'POS@10']
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()
    
    for i, metric in enumerate(pos_metrics):
        ax = axes[i]
        
        for method in results:
            steps = sorted([s for s in results[method].keys() if s <= 10])
            values = [results[method][step].get(metric, 0) for step in steps]
            
            ax.plot(steps, values, marker='o', label=get_method_display_name(method), 
                   color=colors.get(method, '#000000'), linewidth=2, markersize=4)
        
        ax.set_xlabel('Removal Steps')
        ax.set_ylabel(metric)
        ax.set_title(f'{metric} vs Removal Steps (0-10)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 10)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/comprehensive_metric_trends_POS_0_10.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot 2: POS metrics (10-50)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()
    
    for i, metric in enumerate(pos_metrics):
        ax = axes[i]
        
        for method in results:
            steps = sorted([s for s in results[method].keys() if s >= 10 and s <= 50])
            values = [results[method][step].get(metric, 0) for step in steps]
            
            ax.plot(steps, values, marker='o', label=get_method_display_name(method), 
                   color=colors.get(method, '#000000'), linewidth=2, markersize=4)
        
        ax.set_xlabel('Removal Steps')
        ax.set_ylabel(metric)
        ax.set_title(f'{metric} vs Removal Steps (10-50)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_xlim(10, 50)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/comprehensive_metric_trends_POS_10_50.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot 3: NEG metrics (0-10)
    neg_metrics = ['NEG@1', 'NEG@3', 'NEG@5', 'NEG@10']
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()
    
    for i, metric in enumerate(neg_metrics):
        ax = axes[i]
        
        for method in results:
            steps = sorted([s for s in results[method].keys() if s <= 10])
            values = [results[method][step].get(metric, 0) for step in steps]
            
            ax.plot(steps, values, marker='o', label=get_method_display_name(method), 
                   color=colors.get(method, '#000000'), linewidth=2, markersize=4)
        
        ax.set_xlabel('Removal Steps')
        ax.set_ylabel(metric)
        ax.set_title(f'{metric} vs Removal Steps (0-10)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 10)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/comprehensive_metric_trends_NEG_0_10.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot 4: NEG metrics (10-50)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()
    
    for i, metric in enumerate(neg_metrics):
        ax = axes[i]
        
        for method in results:
            steps = sorted([s for s in results[method].keys() if s >= 10 and s <= 50])
            values = [results[method][step].get(metric, 0) for step in steps]
            
            ax.plot(steps, values, marker='o', label=get_method_display_name(method), 
                   color=colors.get(method, '#000000'), linewidth=2, markersize=4)
        
        ax.set_xlabel('Removal Steps')
        ax.set_ylabel(metric)
        ax.set_title(f'{metric} vs Removal Steps (10-50)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_xlim(10, 50)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/comprehensive_metric_trends_NEG_10_50.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot 5: DEL, INS (0-10) - NDCG-P moved to special combination
    other_metrics = ['DEL', 'INS']
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    
    for i, metric in enumerate(other_metrics):
        ax = axes[i]
        
        for method in results:
            steps = sorted([s for s in results[method].keys() if s <= 10])
            values = [results[method][step].get(metric, 0) for step in steps]
            
            ax.plot(steps, values, marker='o', label=get_method_display_name(method), 
                   color=colors.get(method, '#000000'), linewidth=2, markersize=4)
        
        ax.set_xlabel('Removal Steps')
        ax.set_ylabel(metric)
        ax.set_title(f'{metric} vs Removal Steps (0-10)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 10)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/comprehensive_metric_trends_OTHER_0_10.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot 6: DEL, INS (10-50) - NDCG-P moved to special combination
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    
    for i, metric in enumerate(other_metrics):
        ax = axes[i]
        
        for method in results:
            steps = sorted([s for s in results[method].keys() if s >= 10 and s <= 50])
            values = [results[method][step].get(metric, 0) for step in steps]
            
            ax.plot(steps, values, marker='o', label=get_method_display_name(method), 
                   color=colors.get(method, '#000000'), linewidth=2, markersize=4)
        
        ax.set_xlabel('Removal Steps')
        ax.set_ylabel(metric)
        ax.set_title(f'{metric} vs Removal Steps (10-50)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_xlim(10, 50)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/comprehensive_metric_trends_OTHER_10_50.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot 7: NDCG-P, POS@3, POS@5 (0-10) - Special combination
    special_metrics = ['NDCG-P', 'POS@3', 'POS@5']
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    for i, metric in enumerate(special_metrics):
        ax = axes[i]
        
        for method in results:
            steps = sorted([s for s in results[method].keys() if s <= 10])
            values = [results[method][step].get(metric, 0) for step in steps]
            
            ax.plot(steps, values, marker='o', label=get_method_display_name(method), 
                   color=colors.get(method, '#000000'), linewidth=2, markersize=4)
        
        ax.set_xlabel('Removal Steps')
        ax.set_ylabel(metric)
        ax.set_title(f'{metric} vs Removal Steps (0-10)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 10)
    
    plt.tight_layout()
    # Save both PNG and PDF versions
    plt.savefig(f'{output_dir}/comprehensive_metric_trends_NDCGP_POS3_POS5_0_10.png', dpi=300, bbox_inches='tight')
    plt.savefig(f'{output_dir}/comprehensive_metric_trends_NDCGP_POS3_POS5_0_10.pdf', bbox_inches='tight')
    plt.close()

def create_step_comparison_plots_modified(results, output_dir):
    """Create comparison plots at specific steps with modified layout"""
    colors = {
        'lxr': '#1f77b4',
        'diffusion': '#ff7f0e', 
        'lime': '#2ca02c',
        'jaccard': '#d62728',
        'cosine': '#9467bd',
        'shap': '#8c564b',
        'accent': '#e377c2'
    }
    
    # Regular comparison for steps 1, 2, 3, 5, 10 with separate metric groups
    key_steps = [1, 2, 3, 5, 10]
    
    for step in key_steps:
        if any(step in results[method] for method in results):
            # POS metrics in one figure
            pos_metrics = ['POS@1', 'POS@3', 'POS@5', 'POS@10']
            fig, axes = plt.subplots(1, len(pos_metrics), figsize=(16, 4))
            
            for i, metric in enumerate(pos_metrics):
                ax = axes[i]
                
                methods = []
                values = []
                plot_colors = []
                
                for method in results:
                    if step in results[method]:
                        methods.append(get_method_display_name(method))
                        values.append(results[method][step].get(metric, 0))
                        plot_colors.append(colors.get(method, '#000000'))
                
                if values:
                    bars = ax.bar(methods, values, color=plot_colors, alpha=0.8)
                    ax.set_title(f'{metric} at Step {step}')
                    ax.set_ylabel(metric)
                    
                    # Add value labels on bars
                    for bar, value in zip(bars, values):
                        height = bar.get_height()
                        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                               f'{value:.3f}', ha='center', va='bottom', fontsize=8)
            
            plt.tight_layout()
            plt.savefig(f'{output_dir}/comprehensive_comparison_step_{step}_POS.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            # DEL and INS in one figure
            del_ins_metrics = ['DEL', 'INS']
            fig, axes = plt.subplots(1, len(del_ins_metrics), figsize=(8, 4))
            
            for i, metric in enumerate(del_ins_metrics):
                ax = axes[i]
                
                methods = []
                values = []
                plot_colors = []
                
                for method in results:
                    if step in results[method]:
                        methods.append(get_method_display_name(method))
                        values.append(results[method][step].get(metric, 0))
                        plot_colors.append(colors.get(method, '#000000'))
                
                if values:
                    bars = ax.bar(methods, values, color=plot_colors, alpha=0.8)
                    ax.set_title(f'{metric} at Step {step}')
                    ax.set_ylabel(metric)
                    
                    # Add value labels on bars
                    for bar, value in zip(bars, values):
                        height = bar.get_height()
                        ax.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                               f'{value:.3f}', ha='center', va='bottom', fontsize=8)
            
            plt.tight_layout()
            plt.savefig(f'{output_dir}/comprehensive_comparison_step_{step}_DEL_INS.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            # NDCG-P in separate figure
            fig, ax = plt.subplots(1, 1, figsize=(8, 4))
            
            methods = []
            values = []
            plot_colors = []
            
            for method in results:
                if step in results[method]:
                    methods.append(get_method_display_name(method))
                    values.append(results[method][step].get('NDCG-P', 0))
                    plot_colors.append(colors.get(method, '#000000'))
            
            if values:
                bars = ax.bar(methods, values, color=plot_colors, alpha=0.8)
                ax.set_title(f'NDCG-P at Step {step}')
                ax.set_ylabel('NDCG-P')
                
                # Add value labels on bars
                for bar, value in zip(bars, values):
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{value:.3f}', ha='center', va='bottom', fontsize=8)
            
            plt.tight_layout()
            plt.savefig(f'{output_dir}/comprehensive_comparison_step_{step}_NDCGP.png', dpi=300, bbox_inches='tight')
            plt.close()

def create_performance_heatmap(results, output_dir):
    """Create performance heatmap"""
    step = 10  # Use step 10 for comparison
    
    metrics_to_plot = ['DEL', 'INS', 'NDCG-P', 'POS@1', 'POS@3', 'POS@5', 'POS@10',
                      'NEG@1', 'NEG@3', 'NEG@5', 'NEG@10']
    
    data_matrix = []
    method_names = []
    
    for method in results:
        if step in results[method]:
            method_names.append(get_method_display_name(method))
            row = []
            for metric in metrics_to_plot:
                row.append(results[method][step].get(metric, 0))
            data_matrix.append(row)
    
    if data_matrix:
        df = pd.DataFrame(data_matrix, index=method_names, columns=metrics_to_plot)
        
        plt.figure(figsize=(12, 8))
        sns.heatmap(df, annot=True, cmap='RdYlBu_r', center=0.5, fmt='.3f', 
                   cbar_kws={'label': 'Metric Value'})
        plt.title(f'Comprehensive Metrics Comparison at Step {step}')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/comprehensive_heatmap_step_{step}.png', dpi=300, bbox_inches='tight')
        plt.close()

def create_radar_charts_separate(results, output_dir):
    """Create separate radar charts for POS metrics and other metrics"""
    step = 10  # Use step 10 for comparison
    colors = {
        'lxr': '#1f77b4',
        'diffusion': '#ff7f0e', 
        'lime': '#2ca02c',
        'jaccard': '#d62728',
        'cosine': '#9467bd',
        'shap': '#8c564b',
        'accent': '#e377c2'
    }
    
    # Radar chart for POS metrics
    pos_metrics = ['POS@1', 'POS@3', 'POS@5', 'POS@10']
    N = len(pos_metrics)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]  # Complete the circle
    
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
    
    for method in results:
        if step in results[method]:
            values = []
            for metric in pos_metrics:
                values.append(results[method][step].get(metric, 0))
            values += values[:1]  # Complete the circle
            
            ax.plot(angles, values, 'o-', linewidth=2, label=get_method_display_name(method), 
                   color=colors.get(method, '#000000'))
            ax.fill(angles, values, alpha=0.1, color=colors.get(method, '#000000'))
    
    # Set labels
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(pos_metrics)
    ax.set_ylim(0, 1)
    ax.set_title(f'POS Metrics Comparison at Step {step}', size=15, y=1.1)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/comprehensive_radar_step_{step}_POS.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Radar chart for other metrics
    other_metrics = ['DEL', 'INS', 'NDCG-P', 'NEG@1', 'NEG@5']
    N = len(other_metrics)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]  # Complete the circle
    
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
    
    for method in results:
        if step in results[method]:
            values = []
            for metric in other_metrics:
                values.append(results[method][step].get(metric, 0))
            values += values[:1]  # Complete the circle
            
            ax.plot(angles, values, 'o-', linewidth=2, label=get_method_display_name(method), 
                   color=colors.get(method, '#000000'))
            ax.fill(angles, values, alpha=0.1, color=colors.get(method, '#000000'))
    
    # Set labels
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(other_metrics)
    ax.set_ylim(0, 1)
    ax.set_title(f'Other Metrics Comparison at Step {step}', size=15, y=1.1)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/comprehensive_radar_step_{step}_other.png', dpi=300, bbox_inches='tight')
    plt.close()

def create_summary_statistics(results, output_dir):
    """Create summary statistics table"""
    step = 10  # Use step 10 for comparison
    
    metrics = ['DEL', 'INS', 'NDCG-P', 'POS@1', 'POS@3', 'POS@5', 'POS@10',
               'NEG@1', 'NEG@3', 'NEG@5', 'NEG@10']
    
    summary_data = []
    for method in results:
        if step in results[method]:
            row = {'Method': get_method_display_name(method)}
            for metric in metrics:
                row[metric] = results[method][step].get(metric, 0)
            summary_data.append(row)
    
    if summary_data:
        df = pd.DataFrame(summary_data)
        df = df.set_index('Method')
        
        # Save as CSV
        df.to_csv(f'{output_dir}/comprehensive_summary_step_{step}.csv')
        
        # Create a formatted table for display
        fig, ax = plt.subplots(figsize=(15, 8))
        ax.axis('tight')
        ax.axis('off')
        
        table = ax.table(cellText=df.values, rowLabels=df.index, colLabels=df.columns,
                       cellLoc='center', loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1.2, 1.5)
        
        plt.title(f'Comprehensive Summary of All Methods at Step {step}', fontsize=16, pad=20)
        plt.savefig(f'{output_dir}/comprehensive_summary_step_{step}.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Comprehensive summary saved to {output_dir}/comprehensive_summary_step_{step}.csv")

def main():
    parser = argparse.ArgumentParser(description='Create comprehensive visualizations comparing all explanation methods')
    parser.add_argument('--lxr_slurm_file', type=str, required=True,
                       help='Path to the LXR slurm output file')
    parser.add_argument('--diffusion_slurm_file', type=str, required=True,
                       help='Path to the diffusion slurm output file')
    parser.add_argument('--output_dir', type=str, default='comprehensive_visualizations',
                       help='Output directory for visualizations')
    
    args = parser.parse_args()
    
    # Create comprehensive comparison
    print("Creating comprehensive comparison...")
    results = create_comprehensive_comparison(args.lxr_slurm_file, args.diffusion_slurm_file, args.output_dir)
    
    print("Comprehensive visualization complete!")

if __name__ == "__main__":
    main()
