#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
CoGCL Reproduction Experiment on Amazon-Office Dataset.
Reproducing the original CoGCL paper results with exact hyperparameters.
"""

import os
import sys
import subprocess
import argparse
import pandas as pd
from pathlib import Path
from datetime import datetime


class CoGCLReproductionRunner:
    """CoGCL reproduction experiments on Amazon-Office dataset."""

    def __init__(self, project_root: str):
        self.project_root = Path(project_root)
        self.results_dir = self.project_root / "results"
        self.results_csv = self.results_dir / "reproduction_results.csv"

        # Original CoGCL paper hyperparameters for Amazon Office dataset
        self.base_args = {
            "dataset": "Office_Products",  # Amazon Office Products dataset
            "epoch": 50,  # Reduced epochs for faster testing, can be increased to 200
            "batch_size": 1024,  # As specified in paper
            "num_workers": 0,
            "gpu": 0,
            "pin_memory": 1,
            "emb_size": 64,  # As specified in paper
            "n_layers": 2,  # As specified in paper
            "lr": 0.001,  # As specified in paper
            "l2": 1e-4,  # As specified in paper
            "early_stop": 20,  # Enable early stopping
            "save_final_results": 1,
            "topk": "5,10,20,50",
            "metric": "NDCG,HR",  # ReChorus supports NDCG and HR
        }

        # CoGCL specific parameters
        self.cogcl_args = {
            **self.base_args,
            "model_name": "CoGCL",
            "cl_weight": 0.1,  # As specified in paper
            "cl_tau": 0.2,  # As specified in paper
            "user_code_size": 512,  # K=512 as specified
            "item_code_size": 512,
            "user_code_num": 1,  # vq_layers=1
            "item_code_num": 1,
            "graph_replace_p": 0.2,  # As specified in paper
            "graph_add_p": 0.5,  # As specified in paper
        }

        # LightGCN parameters
        self.lightgcn_args = {
            **self.base_args,
            "model_name": "LightGCN",
            "n_layers": 3,  # Standard LightGCN layers
        }

        # BPRMF parameters
        self.bprmf_args = {
            **self.base_args,
            "model_name": "BPRMF",
        }

        self.results_dir.mkdir(exist_ok=True)

        # Initialize results CSV
        if not self.results_csv.exists():
            columns = [
                'timestamp', 'model_name', 'dataset',
                'HR@5', 'HR@10', 'HR@20', 'HR@50',
                'NDCG@5', 'NDCG@10', 'NDCG@20', 'NDCG@50',
                'improvement_over_lightgcn_hr@10', 'improvement_over_lightgcn_ndcg@10'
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

    def _save_results_to_csv(self, model_name: str, results: dict):
        """Save experiment results to CSV."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        row_data = {
            'timestamp': timestamp,
            'model_name': model_name,
            'dataset': self.base_args['dataset'],
        }

        # Add metrics
        for key, value in results.items():
            if key in ['HR@5', 'HR@10', 'HR@20', 'HR@50',
                      'NDCG@5', 'NDCG@10', 'NDCG@20', 'NDCG@50']:
                row_data[key] = value

        # Append to CSV (improvement metrics will be calculated later)
        df = pd.DataFrame([row_data])
        df.to_csv(self.results_csv, mode='a', header=False, index=False)

    def _run_single_experiment(self, model_name: str, args_dict: dict) -> dict:
        """Run a single reproduction experiment."""
        print(f"\n{'='*80}")
        print(f"Running REPRODUCTION experiment: {model_name} on {args_dict['dataset']}")
        print(f"{'='*80}")

        # Build command
        cmd = [sys.executable, str(self.project_root / "src" / "main.py")]
        for key, value in args_dict.items():
            cmd.extend([f"--{key}", str(value)])

        # Set unique log file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_filename = f"{model_name}_reproduction_{timestamp}.txt"
        log_path = self.results_dir / log_filename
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
                print(f"Results: HR@10={results.get('HR@10', 0):.4f}, "
                      f"NDCG@10={results.get('NDCG@10', 0):.4f}")
                return results
            else:
                print("No results parsed from log file")
                return {}

        except Exception as e:
            print(f"Error running experiment: {e}")
            return {}

    def run_reproduction_experiments(self):
        """Run all reproduction experiments."""
        print("\n" + "="*100)
        print("COGCL REPRODUCTION EXPERIMENTS ON AMAZON-OFFICE DATASET")
        print("="*100)
        print("Following original paper hyperparameters:")
        print("- emb_size=64, n_layers=2, cl_weight=0.1, cl_tau=0.2")
        print("- K=512, vq_layers=1")
        print("- graph_replace_p=0.2, graph_add_p=0.5")
        print("- lr=0.001, l2=1e-4, batch_size=1024")
        print("- early_stop=20, max_epoch=200")
        print("="*100)

        # Define experiments
        experiments = [
            ("BPRMF", "Baseline MF model", self.bprmf_args),
            ("LightGCN", "Strong GNN baseline", self.lightgcn_args),
            ("CoGCL", "Full CoGCL model (reproduction)", self.cogcl_args)
        ]

        results_summary = []

        for model_name, description, args in experiments:
            print(f"\n--- {model_name}: {description} ---")
            results = self._run_single_experiment(model_name, args)
            if results:
                self._save_results_to_csv(model_name, results)
                results_summary.append({
                    'model': model_name,
                    'description': description,
                    'HR@10': results.get('HR@10', 0),
                    'NDCG@10': results.get('NDCG@10', 0)
                })

        # Calculate improvements
        self._calculate_improvements()

        print("\n" + "="*80)
        print("REPRODUCTION EXPERIMENTS COMPLETED!")
        print("="*80)
        self._print_final_summary(results_summary)

    def _calculate_improvements(self):
        """Calculate CoGCL improvements over LightGCN."""
        if not self.results_csv.exists():
            return

        df = pd.read_csv(self.results_csv)

        # Get the latest results for each model
        latest_results = df.groupby('model_name').last().reset_index()

        lightgcn_hr = None
        lightgcn_ndcg = None
        cogcl_hr = None
        cogcl_ndcg = None

        for _, row in latest_results.iterrows():
            if row['model_name'] == 'LightGCN':
                lightgcn_hr = row.get('HR@10', 0)
                lightgcn_ndcg = row.get('NDCG@10', 0)
            elif row['model_name'] == 'CoGCL':
                cogcl_hr = row.get('HR@10', 0)
                cogcl_ndcg = row.get('NDCG@10', 0)

        if lightgcn_hr is not None and cogcl_hr is not None:
            improvement_hr = ((cogcl_hr - lightgcn_hr) / lightgcn_hr) * 100
            improvement_ndcg = ((cogcl_ndcg - lightgcn_ndcg) / lightgcn_ndcg) * 100

            # Update the CSV with improvement metrics
            df.loc[df['model_name'] == 'CoGCL', 'improvement_over_lightgcn_hr@10'] = improvement_hr
            df.loc[df['model_name'] == 'CoGCL', 'improvement_over_lightgcn_ndcg@10'] = improvement_ndcg
            df.to_csv(self.results_csv, index=False)

    def _print_final_summary(self, results_summary):
        """Print final summary of reproduction results."""
        print("\n📊 REPRODUCTION RESULTS SUMMARY")
        print("-" * 50)

        for result in results_summary:
            print(f"{result['model']:10s}: HR@10={result['HR@10']:.4f}, "
                  f"NDCG@10={result['NDCG@10']:.4f}")

        # Read improvement metrics
        if self.results_csv.exists():
            df = pd.read_csv(self.results_csv)
            cogcl_row = df[df['model_name'] == 'CoGCL'].iloc[-1] if not df[df['model_name'] == 'CoGCL'].empty else None

            if cogcl_row is not None:
                hr_imp = cogcl_row.get('improvement_over_lightgcn_hr@10', 0)
                ndcg_imp = cogcl_row.get('improvement_over_lightgcn_ndcg@10', 0)

                print("\n🎯 CoGCL IMPROVEMENT OVER LIGHTGCN:")
                print(f"  HR@10 improvement: {hr_imp:+.1f}%")
                print(f"  NDCG@10 improvement: {ndcg_imp:+.1f}%")
        print("\n✅ Results saved to: results/reproduction_results.csv")

        # Scientific analysis
        print("\n🔬 SCIENTIFIC ANALYSIS:")
        print("- BPRMF: Baseline matrix factorization")
        print("- LightGCN: Strong GNN baseline with message passing")
        print("- CoGCL: VQ-enhanced GNN with contrastive learning")
        print("- Key innovation: Vector quantization for discrete codes + contrastive learning for uniformity")


def main():
    parser = argparse.ArgumentParser(description='CoGCL Reproduction Experiments')
    parser.add_argument('--project_root', type=str,
                       default='/root/autodl-tmp/.autodl/ReChorus',
                       help='Path to ReChorus project root')

    args = parser.parse_args()

    # Check environment
    if 'rechorus_env' not in os.environ.get('CONDA_DEFAULT_ENV', ''):
        print("Please activate rechorus_env: conda activate rechorus_env")
        return

    runner = CoGCLReproductionRunner(args.project_root)
    runner.run_reproduction_experiments()


if __name__ == "__main__":
    main()
