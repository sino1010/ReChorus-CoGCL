#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
Generate t-SNE visualizations comparing LightGCN and CoGCL user embeddings.
"""

import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import pandas as pd
from pathlib import Path


def run_baseline_model(model_name, dataset="MovieLens_1M", save_embeddings=True):
    """Run baseline model (LightGCN) and extract embeddings."""
    print(f"Training {model_name} on {dataset}...")

    # Build command for baseline model
    cmd = [
        sys.executable, "src/main.py",
        "--model_name", model_name,
        "--dataset", dataset,
        "--epoch", "100",
        "--batch_size", "2048",
        "--lr", "0.0005",
        "--early_stop", "20",
        "--gpu", "0",
        "--emb_size", "64",
        "--save_final_results", "1"
    ]

    if save_embeddings:
        cmd.extend(["--log_file", f"results/{model_name}_embeddings.txt"])

    # Run the model
    import subprocess
    result = subprocess.run(cmd, cwd="/root/autodl-tmp/.autodl/ReChorus",
                          capture_output=True, text=True)

    if result.returncode != 0:
        print(f"Error training {model_name}: {result.stderr}")
        return None

    print(f"{model_name} training completed")
    return f"results/{model_name}_embeddings.txt"


def extract_user_embeddings_from_saved_model(model_path, model_name, emb_size=64):
    """Extract user embeddings from saved model state dict."""
    try:
        print(f"Loading model from: {model_path}")

        # Load the state dict
        state_dict = torch.load(model_path, map_location='cpu')

        # Extract user embeddings directly from state dict
        user_emb_key = 'user_embedding.weight'
        if user_emb_key in state_dict:
            user_emb = state_dict[user_emb_key].cpu().numpy()
            print(f"Extracted {len(user_emb)} user embeddings with dimension {user_emb.shape[1]}")
            return user_emb
        else:
            print(f"Could not find {user_emb_key} in model state dict")
            return None

    except Exception as e:
        print(f"Error extracting embeddings from {model_name}: {e}")
        return None


def create_tsne_visualization(embeddings_dict, save_path):
    """Create t-SNE visualization comparing different models."""
    print("Creating t-SNE visualizations...")

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    colors = ['blue', 'red']
    model_names = list(embeddings_dict.keys())

    for i, (model_name, embeddings) in enumerate(embeddings_dict.items()):
        print(f"Processing {model_name} embeddings: {embeddings.shape}")

        # Subsample for faster computation (optional)
        n_samples = min(2000, len(embeddings))
        indices = np.random.choice(len(embeddings), n_samples, replace=False)
        emb_subset = embeddings[indices]

        # t-SNE transformation
        tsne = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=1000)
        embeddings_2d = tsne.fit_transform(emb_subset)

        # Plot
        ax = axes[i]
        scatter = ax.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1],
                           c=colors[i], alpha=0.6, s=10, edgecolors='none')

        ax.set_title(f'{model_name} User Embeddings (t-SNE)', fontsize=14)
        ax.set_xlabel('t-SNE Dimension 1')
        ax.set_ylabel('t-SNE Dimension 2')
        ax.grid(True, alpha=0.3)

        # Calculate and display uniformity metric (approximate)
        # Using standard deviation of distances to centroid as uniformity proxy
        centroid = np.mean(embeddings_2d, axis=0)
        distances = np.linalg.norm(embeddings_2d - centroid, axis=1)
        uniformity = np.std(distances)
        ax.text(0.02, 0.98, '.3f',
               transform=ax.transAxes, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"t-SNE visualization saved to: {save_path}")


def main():
    """Main function to generate t-SNE visualizations."""
    os.chdir("/root/autodl-tmp/.autodl/ReChorus")

    # Ensure we're in the right environment
    if 'rechorus_env' not in os.environ.get('CONDA_DEFAULT_ENV', ''):
        print("Please activate rechorus_env: conda activate rechorus_env")
        return

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    embeddings_dict = {}

    # Train and extract embeddings for baseline model (LightGCN)
    print("="*50)
    print("PHASE 1: Training LightGCN (baseline)")
    print("="*50)

    lightgcn_log = run_baseline_model("LightGCN", save_embeddings=True)
    if lightgcn_log:
        # Extract model path from log
        with open(lightgcn_log, 'r') as f:
            content = f.read()
        import re
        model_path_match = re.search(r"Load model from (.*\.pt)", content)
        if model_path_match:
            lightgcn_path = model_path_match.group(1)
            lightgcn_embeddings = extract_user_embeddings_from_saved_model(lightgcn_path, "LightGCN")
            if lightgcn_embeddings is not None:
                embeddings_dict["LightGCN"] = lightgcn_embeddings

    # Use existing CoGCL embeddings from previous run
    print("="*50)
    print("PHASE 2: Using existing CoGCL embeddings")
    print("="*50)

    cogcl_log = "results/tsne_visualization_20251228_152951.txt"
    if os.path.exists(cogcl_log):
        with open(cogcl_log, 'r') as f:
            content = f.read()
        import re
        model_path_match = re.search(r"Load model from (.*\.pt)", content)
        if model_path_match:
            cogcl_path = model_path_match.group(1)
            cogcl_embeddings = extract_user_embeddings_from_saved_model(cogcl_path, "CoGCL")
            if cogcl_embeddings is not None:
                embeddings_dict["CoGCL"] = cogcl_embeddings
    else:
        print("No existing CoGCL embeddings found, training new model...")
        cogcl_log = run_baseline_model("CoGCL", save_embeddings=True)
        if cogcl_log:
            with open(cogcl_log, 'r') as f:
                content = f.read()
            model_path_match = re.search(r"Load model from (.*\.pt)", content)
            if model_path_match:
                cogcl_path = model_path_match.group(1)
                cogcl_embeddings = extract_user_embeddings_from_saved_model(cogcl_path, "CoGCL")
                if cogcl_embeddings is not None:
                    embeddings_dict["CoGCL"] = cogcl_embeddings

    # Create visualization
    if len(embeddings_dict) >= 2:
        save_path = results_dir / "tsne_user_embeddings_comparison.png"
        create_tsne_visualization(embeddings_dict, save_path)
    else:
        print("Need embeddings from at least 2 models for comparison")

    print("="*50)
    print("t-SNE VISUALIZATION COMPLETED!")
    print("="*50)


if __name__ == "__main__":
    main()
