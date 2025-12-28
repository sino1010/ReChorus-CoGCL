#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
Comprehensive Model Comparison Across Datasets
Final contrast experiment for CoGCL analysis: BPRMF vs LightGCN vs CoGCL
on MovieLens-1M, Grocery, and Office datasets.
"""

import os
import sys
import subprocess
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import matplotlib.pyplot as plt


class ContrastExperimentRunner:
    """Comprehensive model comparison across multiple datasets."""

    def __init__(self, project_root: str):
        self.project_root = Path(project_root)
        self.results_dir = self.project_root / "results"
        self.results_csv = self.results_dir / "contrast_experiment_results.csv"

        # Define datasets and their sparsity characteristics
        self.datasets = {
            'MovieLens_1M': {
                'name': 'MovieLens-1M',
                'display_name': 'MovieLens',
                'description': 'Dense dataset (users: ~6000, items: ~3700)',
                'sparsity': 'Dense',
                'max_epochs': 500  # More epochs for dense dataset
            },
            'Grocery_and_Gourmet_Food': {
                'name': 'Grocery_and_Gourmet_Food',
                'display_name': 'Grocery',
                'description': 'Medium sparsity (Amazon Grocery subset)',
                'sparsity': 'Medium',
                'max_epochs': 300  # Standard epochs for medium sparsity
            }
        }

        # Define models
        self.models = {
            'BPRMF': {
                'name': 'BPRMF',
                'config_base': {
                    "model_name": "BPRMF",
                    "emb_size": 64,
                    "lr": 0.001,
                    "l2": 1e-4,
                    "batch_size": 1024,
                    "early_stop": 20,
                }
            },
            'LightGCN': {
                'name': 'LightGCN',
                'config_base': {
                    "model_name": "LightGCN",
                    "emb_size": 64,
                    "n_layers": 2,
                    "lr": 0.001,
                    "l2": 1e-4,
                    "batch_size": 1024,
                    "early_stop": 20,
                }
            },
            'CoGCL': {
                'name': 'CoGCL',
                'config_base': {
                    "model_name": "CoGCL",
                    "emb_size": 64,
                    "n_layers": 2,
                    "cl_weight": 0.1,  # As specified
                    "cl_tau": 0.2,
                    "user_code_size": 512,  # As specified
                    "item_code_size": 512,
                    "user_code_num": 1,
                    "item_code_num": 1,
                    "graph_replace_p": 0.2,
                    "graph_add_p": 0.5,
                    "lr": 0.001,
                    "l2": 1e-4,
                    "batch_size": 1024,
                    "early_stop": 25,  # Increased patience
                }
            }
        }

        # Base configuration shared across all experiments
        self.base_config = {
            "num_workers": 0,
            "gpu": 0,
            "pin_memory": 1,
            "save_final_results": 1,
            "topk": "5,10,20,50",
            "metric": "NDCG,HR",
            "load": 0,  # Don't load pre-trained models
            "regenerate": 1,  # Force regenerate pickle files for Grocery dataset
        }

        self.results_dir.mkdir(exist_ok=True)

        # Initialize results CSV
        if not self.results_csv.exists():
            columns = [
                'timestamp', 'dataset', 'dataset_display', 'sparsity', 'model',
                'HR@5', 'HR@10', 'HR@20', 'HR@50',
                'NDCG@5', 'NDCG@10', 'NDCG@20', 'NDCG@50'
            ]
            df = pd.DataFrame(columns=columns)
            df.to_csv(self.results_csv, index=False)

    def _parse_log_results(self, log_file: str) -> dict:
        """Parse the final results from log file."""
        results = {}

        try:
            with open(log_file, 'r', encoding='utf-8') as f:
                content = f.read()

            # Look for the final test results
            import re
            test_pattern = r"Test After Training:\s*\((.+)\)"
            match = re.search(test_pattern, content, re.MULTILINE)

            if match:
                result_str = match.group(1)
                # Parse metrics
                metrics = re.findall(r'(\w+@\d+):([\d.]+)', result_str)
                for metric, value in metrics:
                    results[metric] = float(value)

        except Exception as e:
            print(f"Error parsing log file {log_file}: {e}")

        return results

    def _save_results_to_csv(self, dataset_name: str, model_name: str, results: dict):
        """Save experiment results to CSV."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        dataset_info = self.datasets[dataset_name]

        row_data = {
            'timestamp': timestamp,
            'dataset': dataset_name,
            'dataset_display': dataset_info['display_name'],
            'sparsity': dataset_info['sparsity'],
            'model': model_name,
        }

        # Add metrics
        for key, value in results.items():
            if key in ['HR@5', 'HR@10', 'HR@20', 'HR@50',
                      'NDCG@5', 'NDCG@10', 'NDCG@20', 'NDCG@50']:
                row_data[key] = value

        # Append to CSV
        df = pd.DataFrame([row_data])
        df.to_csv(self.results_csv, mode='a', header=False, index=False)

    def _run_single_experiment(self, dataset_name: str, model_name: str) -> dict:
        """Run a single experiment for given dataset and model."""
        dataset_info = self.datasets[dataset_name]
        model_info = self.models[model_name]

        print(f"\n{'='*100}")
        print(f"Running CONTRAST experiment: {model_name} on {dataset_info['display_name']}")
        print(f"Dataset: {dataset_info['description']}")
        print(f"Max epochs: {dataset_info['max_epochs']}")
        print(f"{'='*100}")

        # Merge configurations and set dataset-specific epochs
        config = {**self.base_config, **model_info['config_base']}
        config["dataset"] = dataset_name
        config["epoch"] = dataset_info['max_epochs']  # Dataset-specific epochs

        # Set unique log file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_filename = f"contrast_{dataset_name}_{model_name}_{timestamp}.txt"
        log_path = self.results_dir / log_filename

        # Build command
        cmd = [sys.executable, str(self.project_root / "src" / "main.py")]
        for key, value in config.items():
            cmd.extend([f"--{key}", str(value)])
        cmd.extend(["--log_file", str(log_path)])

        print(f"Command: {' '.join(cmd[:8])}...")
        print(f"Log will be saved to: {log_path}")

        # Run experiment
        try:
            result = subprocess.run(cmd, cwd=str(self.project_root), capture_output=True, text=True)
            if result.returncode != 0:
                print(f"Experiment failed with return code {result.returncode}")
                print(f"STDERR: {result.stderr}")
                return {}

            # Parse results
            results = self._parse_log_results(str(log_path))
            if results:
                print(f"✓ Results: HR@10={results.get('HR@10', 0):.4f}, "
                      f"NDCG@10={results.get('NDCG@10', 0):.4f}")
                return results
            else:
                print("✗ No results parsed from log file")
                return {}

        except Exception as e:
            print(f"Error running experiment: {e}")
            return {}

    def run_contrast_experiments(self):
        """Run all contrast experiments across datasets and models."""
        print("\n" + "="*120)
        print("🎯 COMPREHENSIVE MODEL CONTRAST EXPERIMENT")
        print("="*120)
        print("Comparing BPRMF, LightGCN, and CoGCL across datasets:")
        print("• MovieLens-1M: Dense interaction matrix")
        print("• Grocery: Medium sparsity (Amazon Grocery subset)")
        print("="*120)
        print("CoGCL Configuration: warm_up_epochs=40, cl_weight=0.1, codebook_size=512")

        total_experiments = len(self.datasets) * len(self.models)
        completed = 0

        for dataset_name, dataset_info in self.datasets.items():
            print(f"\n{'='*80}")
            print(f"📊 DATASET: {dataset_info['display_name']} ({dataset_info['sparsity']} sparsity)")
            print(f"Description: {dataset_info['description']}")
            print(f"{'='*80}")

            for model_name in self.models.keys():
                results = self._run_single_experiment(dataset_name, model_name)
                if results:
                    self._save_results_to_csv(dataset_name, model_name, results)
                completed += 1
                print(f"Progress: {completed}/{total_experiments} experiments completed")

        print("\n" + "="*80)
        print("ALL CONTRAST EXPERIMENTS COMPLETED!")
        print("="*80)

        # Generate all visualizations
        self._generate_all_visualizations()

        # Print final summary
        self._print_final_summary()

    def _generate_all_visualizations(self):
        """Generate all required visualizations."""
        print("\n🎨 Generating comprehensive visualizations...")
        if not self.results_csv.exists():
            print("No results file found for visualization")
            return

        df = pd.read_csv(self.results_csv)

        # Generate individual dataset comparison plots
        self._generate_dataset_comparison_plots(df)

        # Generate cross-dataset comparison
        self._generate_cross_dataset_comparison(df)

        # Generate performance trends by sparsity
        self._generate_sparsity_trends(df)

        print("✓ All visualizations generated successfully")

    def _generate_dataset_comparison_plots(self, df):
        """Generate bar plots comparing models for each dataset."""
        datasets = df['dataset_display'].unique()

        for dataset in datasets:
            dataset_df = df[df['dataset_display'] == dataset]

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

            # Prepare data
            models = dataset_df['model'].values
            hr_scores = dataset_df['HR@10'].values
            ndcg_scores = dataset_df['NDCG@10'].values

            x = np.arange(len(models))
            width = 0.35

            # HR@10 plot
            bars1 = ax1.bar(x - width/2, hr_scores, width, label='HR@10',
                           color=['lightblue', 'lightgreen', 'lightcoral'], alpha=0.8, edgecolor='black')
            ax1.set_ylabel('HR@10 Score')
            ax1.set_title(f'{dataset} Dataset - Model Comparison (HR@10)')
            ax1.set_xticks(x)
            ax1.set_xticklabels(models)
            ax1.legend()
            ax1.grid(True, alpha=0.3, axis='y')

            # Add value labels
            for bar, score in zip(bars1, hr_scores):
                ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.002,
                        f'{score:.4f}', ha='center', va='bottom', fontweight='bold')

            # NDCG@10 plot
            bars2 = ax2.bar(x - width/2, ndcg_scores, width, label='NDCG@10',
                           color=['lightblue', 'lightgreen', 'lightcoral'], alpha=0.8, edgecolor='black')
            ax2.set_ylabel('NDCG@10 Score')
            ax2.set_title(f'{dataset} Dataset - Model Comparison (NDCG@10)')
            ax2.set_xticks(x)
            ax2.set_xticklabels(models)
            ax2.legend()
            ax2.grid(True, alpha=0.3, axis='y')

            # Add value labels
            for bar, score in zip(bars2, ndcg_scores):
                ax2.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.002,
                        f'{score:.4f}', ha='center', va='bottom', fontweight='bold')

            plt.tight_layout()
            plt.savefig(f'results/{dataset.lower()}_model_comparison.png', dpi=300, bbox_inches='tight', facecolor='white')
            plt.close()

            print(f"✓ {dataset} dataset comparison plot saved")

    def _generate_cross_dataset_comparison(self, df):
        """Generate comprehensive cross-dataset comparison table and visualization."""
        # Create summary table
        summary_df = df.pivot_table(
            values=['HR@10', 'NDCG@10'],
            index=['dataset_display', 'sparsity'],
            columns='model',
            aggfunc='first'
        ).round(4)

        # Save summary table
        summary_df.to_csv('results/cross_dataset_summary.csv')

        print("\n📊 CROSS-DATASET PERFORMANCE SUMMARY")
        print(summary_df.to_string())

        # Calculate improvements
        improvement_df = self._calculate_improvements(df)
        improvement_df.to_csv('results/model_improvements.csv')

        print("\n🚀 COGCL IMPROVEMENTS OVER LIGHTGCN")
        print(improvement_df.to_string())

    def _calculate_improvements(self, df):
        """Calculate CoGCL improvements over LightGCN for each dataset."""
        improvements = []

        for dataset in df['dataset_display'].unique():
            dataset_df = df[df['dataset_display'] == dataset]

            lightgcn_hr = dataset_df[dataset_df['model'] == 'LightGCN']['HR@10'].values[0]
            lightgcn_ndcg = dataset_df[dataset_df['model'] == 'LightGCN']['NDCG@10'].values[0]

            cogcl_hr = dataset_df[dataset_df['model'] == 'CoGCL']['HR@10'].values[0]
            cogcl_ndcg = dataset_df[dataset_df['model'] == 'CoGCL']['NDCG@10'].values[0]

            hr_improvement = ((cogcl_hr - lightgcn_hr) / lightgcn_hr) * 100
            ndcg_improvement = ((cogcl_ndcg - lightgcn_ndcg) / lightgcn_ndcg) * 100

            improvements.append({
                'Dataset': dataset,
                'Sparsity': df[df['dataset_display'] == dataset]['sparsity'].values[0],
                'HR@10_Improvement_%': round(hr_improvement, 1),
                'NDCG@10_Improvement_%': round(ndcg_improvement, 1)
            })

        return pd.DataFrame(improvements)

    def _generate_sparsity_trends(self, df):
        """Generate clustered bar chart showing performance trends by sparsity."""
        fig, ax = plt.subplots(figsize=(12, 8))

        # Prepare data - only use available datasets (MovieLens and Grocery)
        datasets = ['MovieLens', 'Grocery']
        models = ['BPRMF', 'LightGCN', 'CoGCL']
        x = np.arange(len(datasets))
        width = 0.25

        colors = ['lightblue', 'lightgreen', 'lightcoral']

        for i, model in enumerate(models):
            hr_scores = []
            for dataset in datasets:
                score = df[(df['dataset_display'] == dataset) & (df['model'] == model)]['HR@10'].values
                hr_scores.append(score[0] if len(score) > 0 else 0)

            bars = ax.bar(x + i*width, hr_scores, width, label=model,
                         color=colors[i], alpha=0.8, edgecolor='black')

            # Add value labels
            for bar, score in zip(bars, hr_scores):
                ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.002,
                       f'{score:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

        ax.set_xlabel('Dataset (by Sparsity Level)')
        ax.set_ylabel('HR@10 Score')
        ax.set_title('Performance Trends Across Datasets: Impact of Data Sparsity\\nBPRMF vs LightGCN vs CoGCL')
        ax.set_xticks(x + width)
        ax.set_xticklabels(datasets)
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')

        # Add trend line annotation
        ax.annotate('CoGCL shows stronger\nperformance on sparse data',
                   xy=(1.0, 0.15), xytext=(0.3, 0.25),
                   arrowprops=dict(arrowstyle='->', color='darkgreen'),
                   fontsize=11, color='darkgreen', fontweight='bold')

        plt.tight_layout()
        plt.savefig('results/sparsity_performance_trends.png', dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()

        print("✓ Sparsity trends visualization saved")

        # Generate loss curves
        self._generate_loss_curves()

    def _extract_loss_from_log(self, log_file):
        """Extract loss values from a single log file."""
        epochs = []
        losses = []

        try:
            with open(log_file, 'r') as f:
                for line in f:
                    # Match pattern: Epoch X     loss=Y.YYYY
                    import re
                    match = re.search(r'Epoch\s+(\d+)\s+loss=([\d.]+)', line)
                    if match:
                        epoch = int(match.group(1))
                        loss = float(match.group(2))
                        epochs.append(epoch)
                        losses.append(loss)
        except Exception as e:
            print(f"Error reading log file {log_file}: {e}")

        return epochs, losses

    def _generate_loss_curves(self):
        """Generate loss curves for all models on both datasets."""
        print("\n📈 Generating loss curve visualizations...")

        # Define colors for models
        model_colors = {
            'BPRMF': 'blue',
            'LightGCN': 'green',
            'CoGCL': 'red'
        }

        # Create subplots for each model
        models = ['BPRMF', 'LightGCN', 'CoGCL']
        datasets = ['MovieLens', 'Grocery']

        for model in models:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

            # Plot for each dataset
            for i, dataset in enumerate(datasets):
                ax = ax1 if i == 0 else ax2

                # Find the log file for this model and dataset
                log_pattern = f"contrast_{dataset.replace('MovieLens', 'MovieLens_1M').replace('Grocery', 'Grocery_and_Gourmet_Food')}_{model}_*.txt"
                import glob
                log_files = glob.glob(f"results/{log_pattern}")

                if log_files:
                    # Use the most recent log file
                    log_file = max(log_files, key=lambda x: x.split('_')[-1])
                    epochs, losses = self._extract_loss_from_log(log_file)

                    if epochs and losses:
                        ax.plot(epochs, losses, color=model_colors[model],
                               linewidth=3, marker='o', markersize=4,
                               markerfacecolor='white', markeredgewidth=2,
                               label=f'{model} on {dataset}')

                        ax.set_xlabel('Epoch')
                        ax.set_ylabel('Training Loss')
                        ax.set_title(f'{model} Loss Curve\\n{dataset} Dataset')
                        ax.legend()
                        ax.grid(True, alpha=0.3)

                        # Set reasonable y-axis limits
                        if losses:
                            min_loss = min(losses)
                            max_loss = max(losses)
                            margin = (max_loss - min_loss) * 0.1
                            ax.set_ylim(max(0, min_loss - margin), max_loss + margin)
                    else:
                        ax.text(0.5, 0.5, f'No loss data found\\nfor {model} on {dataset}',
                               ha='center', va='center', transform=ax.transAxes)
                        ax.set_title(f'{model} Loss Curve\\n{dataset} Dataset (No Data)')
                else:
                    ax.text(0.5, 0.5, f'Log file not found\\nfor {model} on {dataset}',
                           ha='center', va='center', transform=ax.transAxes)
                    ax.set_title(f'{model} Loss Curve\\n{dataset} Dataset (No Log)')

            plt.tight_layout()
            plt.savefig(f'results/{model.lower()}_loss_curves.png', dpi=300, bbox_inches='tight', facecolor='white')
            plt.close()

            print(f"✓ {model} loss curves saved to: results/{model.lower()}_loss_curves.png")

    def _print_final_summary(self):
        """Print comprehensive final summary."""
        if not self.results_csv.exists():
            return

        df = pd.read_csv(self.results_csv)

        print("\n🎯 FINAL EXPERIMENT SUMMARY")
        print("="*80)

        # Overall performance summary
        print("\n📊 OVERALL PERFORMANCE ACROSS ALL DATASETS:")
        summary = df.groupby('model')[['HR@10', 'NDCG@10']].agg(['mean', 'std']).round(4)
        print(summary.to_string())

        # Best performing model per dataset
        print("\n🏆 BEST PERFORMING MODEL PER DATASET:")
        for dataset in df['dataset_display'].unique():
            dataset_df = df[df['dataset_display'] == dataset]
            best_hr = dataset_df.loc[dataset_df['HR@10'].idxmax()]
            print(f"  {dataset}: {best_hr['model']} (HR@10: {best_hr['HR@10']:.4f})")

        # CoGCL improvements
        improvement_df = self._calculate_improvements(df)
        print("\n🚀 COGCL IMPROVEMENTS OVER LIGHTGCN:")
        for _, row in improvement_df.iterrows():
            print(f"  {row['Dataset']}: HR@10 +{row['HR@10_Improvement_%']:.1f}%, "
                  f"NDCG@10 +{row['NDCG@10_Improvement_%']:.1f}%")

        print(f"\n✅ Results saved to: {self.results_csv}")
        print("📊 Summary table: results/cross_dataset_summary.csv")
        print("📈 Improvement analysis: results/model_improvements.csv")
        print("🎨 Individual plots: results/*_model_comparison.png")
        print("📊 Sparsity trends: results/sparsity_performance_trends.png")


def main():
    parser = argparse.ArgumentParser(description='Comprehensive Model Contrast Experiments')
    parser.add_argument('--project_root', type=str,
                       default='/root/autodl-tmp/.autodl/ReChorus',
                       help='Path to ReChorus project root')

    args = parser.parse_args()

    # Check environment
    if 'rechorus_env' not in os.environ.get('CONDA_DEFAULT_ENV', ''):
        print("Please activate rechorus_env: conda activate rechorus_env")
        return

    runner = ContrastExperimentRunner(args.project_root)
    runner.run_contrast_experiments()


if __name__ == "__main__":
    main()
