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

class ExplanationMethodVisualizer:
    def __init__(self):
        self.methods = ['lxr', 'diffusion', 'lime', 'jaccard', 'cosine', 'shap', 'accent']
        self.colors = {
            'lxr': '#1f77b4',
            'diffusion': '#ff7f0e', 
            'lime': '#2ca02c',
            'jaccard': '#d62728',
            'cosine': '#9467bd',
            'shap': '#8c564b',
            'accent': '#e377c2'
        }
        self.metrics = ['DEL', 'INS', 'NDCG-P', 'POS_at_1', 'POS_at_3', 'POS_at_5', 'POS_at_10', 
                       'NEG_at_1', 'NEG_at_3', 'NEG_at_5', 'NEG_at_10']
        
    def parse_slurm_file(self, file_path):
        """Parse metrics from slurm output file"""
        results = {}
        current_method = None
        
        with open(file_path, 'r') as f:
            content = f.read()
            
        # Split by method sections
        method_sections = re.split(r'============ Start explaining.*?by (\w+) ============', content)
        
        for i in range(1, len(method_sections), 2):
            method_name = method_sections[i].lower()
            section_content = method_sections[i+1] if i+1 < len(method_sections) else ""
            
            # Extract metrics from the section
            metrics_data = self._extract_metrics_from_section(section_content)
            if metrics_data:
                results[method_name] = metrics_data
                
        return results
    
    def _extract_metrics_from_section(self, section_content):
        """Extract metrics data from a method section"""
        metrics_data = {}
        
        # Find the "Average Metrics at Key Steps" section
        steps_match = re.search(r'Average Metrics at Key Steps:(.*?)(?=\n\n|\Z)', 
                               section_content, re.DOTALL)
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
    
    def create_comparison_plots(self, results, output_dir='visualizations'):
        """Create comprehensive comparison plots"""
        Path(output_dir).mkdir(exist_ok=True)
        
        # 1. Line plots for key metrics over removal steps
        self._plot_metric_trends(results, output_dir)
        
        # 2. Bar plots comparing methods at specific steps
        self._plot_method_comparison_bars(results, output_dir)
        
        # 3. Heatmap showing all metrics for all methods
        self._plot_metrics_heatmap(results, output_dir)
        
        # 4. Radar/spider plots for comprehensive comparison
        self._plot_radar_charts(results, output_dir)
        
        # 5. Performance ranking plots
        self._plot_performance_rankings(results, output_dir)
        
        print(f"Visualizations saved to {output_dir}/")
    
    def _plot_metric_trends(self, results, output_dir):
        """Plot trends of key metrics over removal steps"""
        key_metrics = ['DEL', 'INS', 'NDCG-P', 'POS_at_1', 'POS_at_5', 'NEG_at_1', 'NEG_at_5']
        
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        axes = axes.flatten()
        
        for i, metric in enumerate(key_metrics):
            ax = axes[i]
            
            for method in self.methods:
                if method in results:
                    steps = sorted(results[method].keys())
                    values = [results[method][step].get(metric, 0) for step in steps]
                    
                    ax.plot(steps, values, marker='o', label=method.upper(), 
                           color=self.colors.get(method, '#000000'), linewidth=2, markersize=4)
            
            ax.set_xlabel('Removal Steps')
            ax.set_ylabel(metric.replace('_', ' ').title())
            ax.set_title(f'{metric.replace("_", " ").title()} vs Removal Steps')
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            ax.grid(True, alpha=0.3)
        
        # Remove the last unused subplot
        axes[-1].remove()
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/metric_trends.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_method_comparison_bars(self, results, output_dir):
        """Create bar plots comparing methods at specific steps"""
        key_steps = [0, 1, 5, 10, 15, 20]
        key_metrics = ['DEL', 'INS', 'NDCG-P', 'POS_at_1', 'POS_at_5']
        
        for step in key_steps:
            fig, axes = plt.subplots(1, len(key_metrics), figsize=(20, 4))
            
            for i, metric in enumerate(key_metrics):
                ax = axes[i]
                
                methods = []
                values = []
                colors = []
                
                for method in self.methods:
                    if method in results and step in results[method]:
                        methods.append(method.upper())
                        values.append(results[method][step].get(metric, 0))
                        colors.append(self.colors.get(method, '#000000'))
                
                if values:
                    bars = ax.bar(methods, values, color=colors, alpha=0.8)
                    ax.set_title(f'{metric.replace("_", " ").title()} at Step {step}')
                    ax.set_ylabel(metric.replace('_', ' ').title())
                    
                    # Add value labels on bars
                    for bar, value in zip(bars, values):
                        height = bar.get_height()
                        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                               f'{value:.3f}', ha='center', va='bottom', fontsize=8)
            
            plt.tight_layout()
            plt.savefig(f'{output_dir}/method_comparison_step_{step}.png', dpi=300, bbox_inches='tight')
            plt.close()
    
    def _plot_metrics_heatmap(self, results, output_dir):
        """Create heatmap showing all metrics for all methods"""
        # Use step 10 for comparison
        step = 10
        
        metrics_to_plot = ['DEL', 'INS', 'NDCG-P', 'POS_at_1', 'POS_at_3', 'POS_at_5', 'POS_at_10',
                          'NEG_at_1', 'NEG_at_3', 'NEG_at_5', 'NEG_at_10']
        
        data_matrix = []
        method_names = []
        
        for method in self.methods:
            if method in results and step in results[method]:
                method_names.append(method.upper())
                row = []
                for metric in metrics_to_plot:
                    row.append(results[method][step].get(metric, 0))
                data_matrix.append(row)
        
        if data_matrix:
            df = pd.DataFrame(data_matrix, index=method_names, columns=metrics_to_plot)
            
            plt.figure(figsize=(12, 8))
            sns.heatmap(df, annot=True, cmap='RdYlBu_r', center=0.5, fmt='.3f', 
                       cbar_kws={'label': 'Metric Value'})
            plt.title(f'Metrics Comparison at Step {step}')
            plt.tight_layout()
            plt.savefig(f'{output_dir}/metrics_heatmap_step_{step}.png', dpi=300, bbox_inches='tight')
            plt.close()
    
    def _plot_radar_charts(self, results, output_dir):
        """Create radar charts for comprehensive method comparison"""
        # Use step 10 for comparison
        step = 10
        
        # Select key metrics for radar chart
        metrics = ['DEL', 'INS', 'NDCG-P', 'POS_at_1', 'POS_at_5', 'NEG_at_1', 'NEG_at_5']
        
        # Number of variables
        N = len(metrics)
        
        # Create angle for each metric
        angles = [n / float(N) * 2 * np.pi for n in range(N)]
        angles += angles[:1]  # Complete the circle
        
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
        
        for method in self.methods:
            if method in results and step in results[method]:
                values = []
                for metric in metrics:
                    values.append(results[method][step].get(metric, 0))
                values += values[:1]  # Complete the circle
                
                ax.plot(angles, values, 'o-', linewidth=2, label=method.upper(), 
                       color=self.colors.get(method, '#000000'))
                ax.fill(angles, values, alpha=0.1, color=self.colors.get(method, '#000000'))
        
        # Set labels
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metrics)
        ax.set_ylim(0, 1)
        ax.set_title(f'Method Comparison at Step {step}', size=15, y=1.1)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/radar_chart_step_{step}.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_performance_rankings(self, results, output_dir):
        """Create performance ranking plots"""
        # Use step 10 for comparison
        step = 10
        
        # Define which metrics are better when higher/lower
        higher_better = ['NDCG-P', 'POS_at_1', 'POS_at_3', 'POS_at_5', 'POS_at_10', 
                        'NEG_at_1', 'NEG_at_3', 'NEG_at_5', 'NEG_at_10']
        lower_better = ['DEL', 'INS']
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Plot for metrics where higher is better
        ax1 = axes[0]
        higher_metrics = ['NDCG-P', 'POS_at_1', 'POS_at_5']
        higher_data = []
        method_names = []
        
        for method in self.methods:
            if method in results and step in results[method]:
                method_names.append(method.upper())
                row = []
                for metric in higher_metrics:
                    row.append(results[method][step].get(metric, 0))
                higher_data.append(row)
        
        if higher_data:
            df_higher = pd.DataFrame(higher_data, index=method_names, columns=higher_metrics)
            df_higher.plot(kind='bar', ax=ax1, color=['#1f77b4', '#ff7f0e', '#2ca02c'])
            ax1.set_title('Metrics Where Higher is Better')
            ax1.set_ylabel('Score')
            ax1.legend()
            ax1.tick_params(axis='x', rotation=45)
        
        # Plot for metrics where lower is better
        ax2 = axes[1]
        lower_metrics = ['DEL', 'INS']
        lower_data = []
        
        for method in self.methods:
            if method in results and step in results[method]:
                row = []
                for metric in lower_metrics:
                    row.append(results[method][step].get(metric, 0))
                lower_data.append(row)
        
        if lower_data:
            df_lower = pd.DataFrame(lower_data, index=method_names, columns=lower_metrics)
            df_lower.plot(kind='bar', ax=ax2, color=['#d62728', '#9467bd'])
            ax2.set_title('Metrics Where Lower is Better')
            ax2.set_ylabel('Score')
            ax2.legend()
            ax2.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/performance_rankings_step_{step}.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def create_summary_table(self, results, output_dir='visualizations'):
        """Create a summary table of results"""
        step = 10  # Use step 10 for comparison
        
        summary_data = []
        for method in self.methods:
            if method in results and step in results[method]:
                row = {'Method': method.upper()}
                for metric in self.metrics:
                    row[metric] = results[method][step].get(metric, 0)
                summary_data.append(row)
        
        if summary_data:
            df = pd.DataFrame(summary_data)
            df = df.set_index('Method')
            
            # Save as CSV
            df.to_csv(f'{output_dir}/summary_table_step_{step}.csv')
            
            # Create a formatted table for display
            fig, ax = plt.subplots(figsize=(15, 8))
            ax.axis('tight')
            ax.axis('off')
            
            table = ax.table(cellText=df.values, rowLabels=df.index, colLabels=df.columns,
                           cellLoc='center', loc='center')
            table.auto_set_font_size(False)
            table.set_fontsize(9)
            table.scale(1.2, 1.5)
            
            plt.title(f'Summary of All Metrics at Step {step}', fontsize=16, pad=20)
            plt.savefig(f'{output_dir}/summary_table_step_{step}.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"Summary table saved to {output_dir}/summary_table_step_{step}.csv")

def main():
    parser = argparse.ArgumentParser(description='Create visualizations for explanation method comparison')
    parser.add_argument('--slurm_file', type=str, required=True,
                       help='Path to the slurm output file containing metrics results')
    parser.add_argument('--output_dir', type=str, default='visualizations',
                       help='Output directory for visualizations')
    
    args = parser.parse_args()
    
    # Create visualizer
    visualizer = ExplanationMethodVisualizer()
    
    # Parse results from slurm file
    print(f"Parsing results from {args.slurm_file}...")
    results = visualizer.parse_slurm_file(args.slurm_file)
    
    print(f"Found results for methods: {list(results.keys())}")
    
    # Create visualizations
    print("Creating visualizations...")
    visualizer.create_comparison_plots(results, args.output_dir)
    
    # Create summary table
    visualizer.create_summary_table(results, args.output_dir)
    
    print("Visualization complete!")

if __name__ == "__main__":
    main()
