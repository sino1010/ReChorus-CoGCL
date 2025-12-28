#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
CoGCL Hyperparameter Sensitivity Analysis on Amazon-Office Dataset.
Systematic evaluation of cl_weight (λ) and codebook_size (K) sensitivity.
"""

import os
import sys
import subprocess
import argparse
import pandas as pd
from pathlib import Path
from datetime import datetime


class CoGCLHyperparameterRunner:
    """CoGCL hyperparameter sensitivity analysis on Amazon-Office dataset."""

    def __init__(self, project_root: str):
        self.project_root = Path(project_root)
        self.results_dir = self.project_root / "results"
        self.results_csv = self.results_dir / "hyperparameter_results.csv"

        # Base parameters for Amazon Office dataset
        self.base_args = {
            "dataset": "Office_Products",  # Amazon Office Products dataset
            "epoch": 80,  # Sufficient epochs for hyperparameter testing
            "batch_size": 1024,  # As specified in paper
            "num_workers": 0,
            "gpu": 0,
            "pin_memory": 1,
            "emb_size": 64,  # As specified in paper
            "n_layers": 2,  # As specified in paper
            "lr": 0.001,  # As specified in paper
            "l2": 1e-4,  # As specified in paper
            "early_stop": 15,  # Enable early stopping
            "save_final_results": 1,
            "topk": "5,10,20,50",
            "metric": "NDCG,HR",  # ReChorus supports NDCG and HR
            "model_name": "CoGCL",
            "cl_tau": 0.2,  # As specified in paper
            "user_code_num": 1,  # vq_layers=1
            "item_code_num": 1,
            "graph_replace_p": 0.2,  # As specified in paper
            "graph_add_p": 0.5,  # As specified in paper
            "load": 0,  # CRITICAL: Do not load pre-trained models for hyperparameter experiments
        }

        self.results_dir.mkdir(exist_ok=True)

        # Initialize results CSV
        if not self.results_csv.exists():
            columns = [
                'timestamp', 'experiment_type', 'parameter_name', 'parameter_value',
                'dataset', 'HR@5', 'HR@10', 'HR@20', 'HR@50',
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

    def _save_results_to_csv(self, experiment_type: str, param_name: str, param_value: str, results: dict):
        """Save experiment results to CSV."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        row_data = {
            'timestamp': timestamp,
            'experiment_type': experiment_type,
            'parameter_name': param_name,
            'parameter_value': param_value,
            'dataset': self.base_args['dataset'],
        }

        # Add metrics
        for key, value in results.items():
            if key in ['HR@5', 'HR@10', 'HR@20', 'HR@50',
                      'NDCG@5', 'NDCG@10', 'NDCG@20', 'NDCG@50']:
                row_data[key] = value

        # Append to CSV
        df = pd.DataFrame([row_data])
        df.to_csv(self.results_csv, mode='a', header=False, index=False)

    def _run_single_experiment(self, experiment_type: str, param_name: str, param_value: str, args_dict: dict) -> dict:
        """Run a single hyperparameter experiment."""
        print(f"\n{'='*90}")
        print(f"Running HYPERPARAMETER experiment: {experiment_type}")
        print(f"Parameter: {param_name} = {param_value}")
        print(f"{'='*90}")

        # Build command
        cmd = [sys.executable, str(self.project_root / "src" / "main.py")]
        for key, value in args_dict.items():
            cmd.extend([f"--{key}", str(value)])

        # Set unique log file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_filename = f"{experiment_type}_{param_name}_{str(param_value).replace('.', '_')}_{timestamp}.txt"
        log_path = self.results_dir / log_filename
        cmd.extend(["--log_file", str(log_path)])

        print(f"Command: {' '.join(cmd[:10])}...")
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
                print(f"Results: HR@10={results.get('HR@10', 0):.4f}, "
                      f"NDCG@10={results.get('NDCG@10', 0):.4f}")
                return results
            else:
                print("No results parsed from log file")
                return {}

        except Exception as e:
            print(f"Error running experiment: {e}")
            return {}

    def run_lambda_sensitivity_experiment(self):
        """Run cl_weight (λ) sensitivity analysis."""
        print("\n🔬 CL_WEIGHT (λ) SENSITIVITY ANALYSIS")
        print("=" * 50)
        print("Testing cl_weight ∈ [0.01, 0.05, 0.1, 0.2, 1.0]")
        print("Fixed parameters: K=512, other hyperparameters unchanged")

        lambda_values = [0.01, 0.05, 0.1, 0.2, 1.0]

        for i, lambda_val in enumerate(lambda_values):
            # Configure experiment with fixed K=512 and unique random seed
            args = self.base_args.copy()
            args.update({
                "cl_weight": lambda_val,
                "user_code_size": 512,  # Fixed K=512
                "item_code_size": 512,
                "random_seed": 1000 + i,  # Unique random seed for each experiment
            })

            results = self._run_single_experiment(
                "lambda_sensitivity",
                "cl_weight",
                lambda_val,
                args
            )

            if results:
                self._save_results_to_csv("lambda_sensitivity", "cl_weight", str(lambda_val), results)

    def run_k_sensitivity_experiment(self):
        """Run codebook_size (K) sensitivity analysis."""
        print("\n🔬 CODEBOOK_SIZE (K) SENSITIVITY ANALYSIS")
        print("=" * 50)
        print("Testing codebook_size ∈ [128, 256, 512, 1024, 2048]")
        print("Fixed parameters: cl_weight=0.1, other hyperparameters unchanged")

        k_values = [128, 256, 512, 1024, 2048]

        for i, k_val in enumerate(k_values):
            # Configure experiment with fixed cl_weight=0.1 and unique random seed
            args = self.base_args.copy()
            args.update({
                "cl_weight": 0.1,  # Fixed λ=0.1
                "user_code_size": k_val,
                "item_code_size": k_val,
                "random_seed": 2000 + i,  # Unique random seed for each experiment
            })

            results = self._run_single_experiment(
                "k_sensitivity",
                "codebook_size",
                k_val,
                args
            )

            if results:
                self._save_results_to_csv("k_sensitivity", "codebook_size", str(k_val), results)

    def _generate_visualizations(self):
        """Generate hyperparameter sensitivity visualizations."""
        if not self.results_csv.exists():
            print("No results file found for visualization")
            return

        df = pd.read_csv(self.results_csv)

        print("\n📈 Generating hyperparameter sensitivity visualizations...")
        # Separate data for each experiment
        lambda_df = df[df['experiment_type'] == 'lambda_sensitivity'].copy()
        k_df = df[df['experiment_type'] == 'k_sensitivity'].copy()

        # Generate lambda sensitivity plot
        if not lambda_df.empty:
            self._plot_lambda_sensitivity(lambda_df)

        # Generate K sensitivity plot
        if not k_df.empty:
            self._plot_k_sensitivity(k_df)

    def _plot_lambda_sensitivity(self, df):
        """Plot cl_weight sensitivity analysis."""
        import matplotlib.pyplot as plt
        import numpy as np

        # Convert parameter values to float for sorting
        df = df.copy()
        df['param_float'] = df['parameter_value'].astype(float)
        df = df.sort_values('param_float')

        lambda_values = df['param_float'].values
        hr_scores = df['HR@10'].values
        ndcg_scores = df['NDCG@10'].values

        fig, ax = plt.subplots(figsize=(14, 8))

        # Plot lines with markers
        ax.plot(lambda_values, hr_scores, 'o-', color='skyblue', linewidth=3, markersize=8,
                label='HR@10', markerfacecolor='white', markeredgewidth=2)
        ax.plot(lambda_values, ndcg_scores, 's-', color='lightcoral', linewidth=3, markersize=8,
                label='NDCG@10', markerfacecolor='white', markeredgewidth=2)

        ax.set_xlabel('Contrastive Loss Weight (λ)', fontsize=14, labelpad=15)
        ax.set_ylabel('Performance Score', fontsize=14, labelpad=15)
        ax.set_title('CoGCL λ Sensitivity Analysis\\nAmazon Office Products Dataset (K=512 fixed)',
                    fontsize=16, pad=30)

        # Set x-axis to log scale for better visualization
        ax.set_xscale('log')
        ax.set_xticks(lambda_values)
        ax.set_xticklabels([f'{x:.2f}' for x in lambda_values], fontsize=12)

        ax.legend(fontsize=12, loc='best')
        ax.grid(True, alpha=0.3, axis='both')

        # Set consistent y-axis range for comparison
        ax.set_ylim(0, 0.35)  # Based on ablation study results

        # Add value labels
        for i, (x, y_hr, y_ndcg) in enumerate(zip(lambda_values, hr_scores, ndcg_scores)):
            ax.text(x, y_hr + 0.005, f'{y_hr:.4f}', ha='center', va='bottom',
                   fontsize=10, fontweight='bold', color='skyblue')
            ax.text(x, y_ndcg - 0.008, f'{y_ndcg:.4f}', ha='center', va='top',
                   fontsize=10, fontweight='bold', color='lightcoral')

        plt.tight_layout()
        plt.savefig('results/lambda_sensitivity_analysis.png', dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()

        print("✓ Lambda sensitivity plot saved to: results/lambda_sensitivity_analysis.png")

    def _plot_k_sensitivity(self, df):
        """Plot codebook_size sensitivity analysis."""
        import matplotlib.pyplot as plt
        import numpy as np

        # Convert parameter values to int for sorting
        df = df.copy()
        df['param_int'] = df['parameter_value'].astype(int)
        df = df.sort_values('param_int')

        k_values = df['param_int'].values
        hr_scores = df['HR@10'].values
        ndcg_scores = df['NDCG@10'].values

        fig, ax = plt.subplots(figsize=(14, 8))

        # Plot lines with markers
        ax.plot(k_values, hr_scores, 'o-', color='skyblue', linewidth=3, markersize=8,
                label='HR@10', markerfacecolor='white', markeredgewidth=2)
        ax.plot(k_values, ndcg_scores, 's-', color='lightcoral', linewidth=3, markersize=8,
                label='NDCG@10', markerfacecolor='white', markeredgewidth=2)

        ax.set_xlabel('Codebook Size (K)', fontsize=14, labelpad=15)
        ax.set_ylabel('Performance Score', fontsize=14, labelpad=15)
        ax.set_title('CoGCL K Sensitivity Analysis\\nAmazon Office Products Dataset (λ=0.1 fixed)',
                    fontsize=16, pad=30)

        # Set x-axis to log scale for better visualization
        ax.set_xscale('log', base=2)
        ax.set_xticks(k_values)
        ax.set_xticklabels([str(int(x)) for x in k_values], fontsize=12)

        ax.legend(fontsize=12, loc='best')
        ax.grid(True, alpha=0.3, axis='both')

        # Set consistent y-axis range for comparison (same as lambda plot)
        ax.set_ylim(0, 0.35)

        # Add value labels
        for i, (x, y_hr, y_ndcg) in enumerate(zip(k_values, hr_scores, ndcg_scores)):
            ax.text(x, y_hr + 0.005, f'{y_hr:.4f}', ha='center', va='bottom',
                   fontsize=10, fontweight='bold', color='skyblue')
            ax.text(x, y_ndcg - 0.008, f'{y_ndcg:.4f}', ha='center', va='top',
                   fontsize=10, fontweight='bold', color='lightcoral')

        plt.tight_layout()
        plt.savefig('results/k_sensitivity_analysis.png', dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()

        print("✓ K sensitivity plot saved to: results/k_sensitivity_analysis.png")

    def run_hyperparameter_experiments(self):
        """Run all hyperparameter sensitivity experiments."""
        print("\n" + "="*100)
        print("COGCL HYPERPARAMETER SENSITIVITY ANALYSIS ON AMAZON-OFFICE DATASET")
        print("="*100)
        print("Systematic evaluation of critical hyperparameters:")
        print("1. λ (cl_weight) sensitivity: [0.01, 0.05, 0.1, 0.2, 1.0] with K=512 fixed")
        print("2. K (codebook_size) sensitivity: [128, 256, 512, 1024, 2048] with λ=0.1 fixed")
        print("="*100)

        # Run lambda sensitivity experiments
        self.run_lambda_sensitivity_experiment()

        # Run K sensitivity experiments
        self.run_k_sensitivity_experiment()

        print("\n" + "="*80)
        print("HYPERPARAMETER EXPERIMENTS COMPLETED!")
        print("="*80)

        # Generate visualizations
        self._generate_visualizations()

        # Print summary
        self._print_hyperparameter_summary()

    def _print_hyperparameter_summary(self):
        """Print hyperparameter sensitivity summary."""
        if not self.results_csv.exists():
            return

        df = pd.read_csv(self.results_csv)

        print("\n📊 HYPERPARAMETER SENSITIVITY SUMMARY")
        print("-" * 70)

        # Lambda sensitivity summary
        lambda_df = df[df['experiment_type'] == 'lambda_sensitivity']
        if not lambda_df.empty:
            print("\n🔬 λ (cl_weight) Sensitivity Analysis:")
            lambda_df = lambda_df.copy()
            lambda_df['param_float'] = lambda_df['parameter_value'].astype(float)
            lambda_df = lambda_df.sort_values('param_float')

            for _, row in lambda_df.iterrows():
                print(f"  λ={str(row['parameter_value']):5s}: HR@10={row['HR@10']:.4f}, NDCG@10={row['NDCG@10']:.4f}")

        # K sensitivity summary
        k_df = df[df['experiment_type'] == 'k_sensitivity']
        if not k_df.empty:
            print("\n🔬 K (codebook_size) Sensitivity Analysis:")
            k_df = k_df.copy()
            k_df['param_int'] = k_df['parameter_value'].astype(int)
            k_df = k_df.sort_values('param_int')

            for _, row in k_df.iterrows():
                print(f"  K={row['parameter_value']:5s}: HR@10={row['HR@10']:.4f}, NDCG@10={row['NDCG@10']:.4f}")

        print(f"\n✅ Results saved to: {self.results_csv}")
        print("📈 Visualizations saved to: results/lambda_sensitivity_analysis.png & results/k_sensitivity_analysis.png")


def main():
    parser = argparse.ArgumentParser(description='CoGCL Hyperparameter Sensitivity Experiments')
    parser.add_argument('--project_root', type=str,
                       default='/root/autodl-tmp/.autodl/ReChorus',
                       help='Path to ReChorus project root')

    args = parser.parse_args()

    # Check environment
    if 'rechorus_env' not in os.environ.get('CONDA_DEFAULT_ENV', ''):
        print("Please activate rechorus_env: conda activate rechorus_env")
        return

    runner = CoGCLHyperparameterRunner(args.project_root)
    runner.run_hyperparameter_experiments()


if __name__ == "__main__":
    main()
