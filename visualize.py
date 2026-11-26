"""
Smart Dice Board Game - Visualization Script
==============================================
Generates comprehensive plots comparing the three DRL algorithms
(DQN, PPO, A2C) across all board configurations.

Plots generated:
1. Total reward vs training episodes (per experiment)
2. Average moves vs training episodes (per experiment)
3. Success rate vs training episodes (per experiment)
4. Algorithm comparison bar charts
5. Combined comparison dashboard
6. Action distribution heatmaps
7. Board visualization with snakes and ladders
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

from environment import get_board_config, make_env


# ========== Color Scheme ==========
COLORS = {
    "DQN": "#2196F3",   # Blue
    "PPO": "#FF5722",   # Deep Orange
    "A2C": "#4CAF50",   # Green
}

ALGO_MARKERS = {
    "DQN": "o",
    "PPO": "s",
    "A2C": "^",
}


def smooth(values, window=10):
    """Apply moving average smoothing."""
    if len(values) < window:
        return values
    smoothed = np.convolve(values, np.ones(window) / window, mode="valid")
    return smoothed


# ========== Individual Training Curves ==========

def plot_training_curves(all_results, output_dir):
    """Plot reward, length, and success curves for each experiment."""
    for exp_key in sorted(all_results.keys()):
        if not exp_key.startswith("experiment_"):
            continue
        exp_id = int(exp_key.split("_")[1])
        exp_data = all_results[exp_key]
        cfg = get_board_config(exp_id)

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        fig.suptitle(f"Training Curves - {cfg['name']}", fontsize=14, fontweight="bold")

        for algo_name in ["DQN", "PPO", "A2C"]:
            if algo_name not in exp_data:
                continue
            metrics = exp_data[algo_name]["training_metrics"]
            color = COLORS[algo_name]
            marker = ALGO_MARKERS[algo_name]

            eval_points = metrics.get("eval_points", [])
            eval_rewards = metrics.get("eval_rewards", [])
            eval_lengths = metrics.get("eval_lengths", [])
            eval_success = metrics.get("eval_success_rates", [])

            # Plot 1: Reward vs Timesteps
            if eval_points and eval_rewards:
                axes[0].plot(eval_points, eval_rewards, color=color, marker=marker,
                           markersize=4, label=algo_name, linewidth=1.5, alpha=0.9)

            # Plot 2: Episode Length vs Timesteps
            if eval_points and eval_lengths:
                axes[1].plot(eval_points, eval_lengths, color=color, marker=marker,
                           markersize=4, label=algo_name, linewidth=1.5, alpha=0.9)

            # Plot 3: Success Rate vs Timesteps
            if eval_points and eval_success:
                success_pct = [s * 100 for s in eval_success]
                axes[2].plot(eval_points, success_pct, color=color, marker=marker,
                           markersize=4, label=algo_name, linewidth=1.5, alpha=0.9)

        # Formatting
        axes[0].set_title("Average Reward vs Training Timesteps")
        axes[0].set_xlabel("Timesteps")
        axes[0].set_ylabel("Average Reward")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        axes[1].set_title("Average Episode Length vs Training Timesteps")
        axes[1].set_xlabel("Timesteps")
        axes[1].set_ylabel("Average Steps per Episode")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        axes[2].set_title("Success Rate vs Training Timesteps")
        axes[2].set_xlabel("Timesteps")
        axes[2].set_ylabel("Success Rate (%)")
        axes[2].set_ylim(-5, 105)
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        path = os.path.join(output_dir, f"training_curves_exp{exp_id}.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {path}")


# ========== Algorithm Comparison Bar Charts ==========

def plot_comparison_bars(all_results, output_dir):
    """Create bar charts comparing algorithms across experiments."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle("Algorithm Comparison Across Board Configurations",
                 fontsize=14, fontweight="bold")

    exp_names = []
    algo_names = ["DQN", "PPO", "A2C"]

    # Collect data
    rewards_data = {algo: [] for algo in algo_names}
    lengths_data = {algo: [] for algo in algo_names}
    success_data = {algo: [] for algo in algo_names}

    for exp_key in sorted(all_results.keys()):
        if not exp_key.startswith("experiment_"):
            continue
        exp_id = int(exp_key.split("_")[1])
        exp_data = all_results[exp_key]
        cfg = get_board_config(exp_id)
        exp_names.append(f"Exp {exp_id}\n({cfg['board_size']} sq)")

        for algo_name in algo_names:
            if algo_name in exp_data and "eval_results" in exp_data[algo_name]:
                eval_res = exp_data[algo_name]["eval_results"]
                rewards_data[algo_name].append(eval_res["mean_reward"])
                lengths_data[algo_name].append(eval_res["mean_length"])
                success_data[algo_name].append(eval_res["success_rate"] * 100)
            else:
                rewards_data[algo_name].append(0)
                lengths_data[algo_name].append(0)
                success_data[algo_name].append(0)

    x = np.arange(len(exp_names))
    width = 0.25

    # Reward comparison
    for i, algo in enumerate(algo_names):
        axes[0].bar(x + i * width, rewards_data[algo], width,
                    label=algo, color=COLORS[algo], alpha=0.85)
    axes[0].set_title("Average Reward")
    axes[0].set_xticks(x + width)
    axes[0].set_xticklabels(exp_names)
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    # Length comparison
    for i, algo in enumerate(algo_names):
        axes[1].bar(x + i * width, lengths_data[algo], width,
                    label=algo, color=COLORS[algo], alpha=0.85)
    axes[1].set_title("Average Episode Length (steps)")
    axes[1].set_xticks(x + width)
    axes[1].set_xticklabels(exp_names)
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)

    # Success rate comparison
    for i, algo in enumerate(algo_names):
        axes[2].bar(x + i * width, success_data[algo], width,
                    label=algo, color=COLORS[algo], alpha=0.85)
    axes[2].set_title("Success Rate (%)")
    axes[2].set_xticks(x + width)
    axes[2].set_xticklabels(exp_names)
    axes[2].set_ylim(0, 110)
    axes[2].legend()
    axes[2].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, "algorithm_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ========== Comprehensive Dashboard ==========

def plot_dashboard(all_results, output_dir):
    """Create a comprehensive 3x3 dashboard: rows=experiments, cols=metrics."""
    fig, axes = plt.subplots(3, 3, figsize=(20, 15))
    fig.suptitle("Deep RL Algorithm Comparison Dashboard\n"
                 "Smart Dice Board Game", fontsize=16, fontweight="bold", y=0.98)

    metric_titles = ["Average Reward", "Episode Length", "Success Rate (%)"]

    for row, exp_key in enumerate(sorted(all_results.keys())):
        if not exp_key.startswith("experiment_"):
            continue
        exp_id = int(exp_key.split("_")[1])
        exp_data = all_results[exp_key]
        cfg = get_board_config(exp_id)

        for algo_name in ["DQN", "PPO", "A2C"]:
            if algo_name not in exp_data:
                continue
            metrics = exp_data[algo_name]["training_metrics"]
            color = COLORS[algo_name]

            eval_points = metrics.get("eval_points", [])
            eval_rewards = metrics.get("eval_rewards", [])
            eval_lengths = metrics.get("eval_lengths", [])
            eval_success = metrics.get("eval_success_rates", [])

            if eval_points:
                axes[row, 0].plot(eval_points, eval_rewards, color=color,
                                label=algo_name, linewidth=1.5)
                axes[row, 1].plot(eval_points, eval_lengths, color=color,
                                label=algo_name, linewidth=1.5)
                success_pct = [s * 100 for s in eval_success]
                axes[row, 2].plot(eval_points, success_pct, color=color,
                                label=algo_name, linewidth=1.5)

        for col in range(3):
            axes[row, col].set_xlabel("Timesteps")
            axes[row, col].legend(fontsize=9)
            axes[row, col].grid(True, alpha=0.3)
            if row == 0:
                axes[row, col].set_title(metric_titles[col], fontsize=12)

        # Row label
        axes[row, 0].set_ylabel(f"Exp {exp_id}: {cfg['board_size']} squares\n{metric_titles[0]}")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    path = os.path.join(output_dir, "dashboard.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ========== Board Visualization ==========

def plot_board(experiment_id, output_dir):
    """Visualize the board with snakes and ladders."""
    cfg = get_board_config(experiment_id)
    board_size = cfg["board_size"]
    snakes = cfg["snakes"]
    ladders = cfg["ladders"]

    cols = 10
    rows = (board_size + cols - 1) // cols

    fig, ax = plt.subplots(figsize=(12, max(4, rows * 1.2)))
    ax.set_title(f"Board Configuration - {cfg['name']}", fontsize=14, fontweight="bold")

    # Draw grid
    for sq in range(1, board_size + 1):
        row_idx = (sq - 1) // cols
        col_idx = (sq - 1) % cols
        # Zigzag: even rows left->right, odd rows right->left
        if row_idx % 2 == 1:
            col_idx = cols - 1 - col_idx

        x = col_idx
        y = row_idx

        # Color based on type
        if sq == 1:
            color = "#81D4FA"  # Start - light blue
        elif sq == board_size:
            color = "#FFD54F"  # Goal - gold
        elif sq in snakes:
            color = "#EF9A9A"  # Snake - light red
        elif sq in ladders:
            color = "#A5D6A7"  # Ladder - light green
        else:
            color = "#F5F5F5"  # Normal - white-ish

        rect = plt.Rectangle((x, y), 0.9, 0.9, facecolor=color, edgecolor="gray", linewidth=1)
        ax.add_patch(rect)

        # Square number
        ax.text(x + 0.45, y + 0.45, str(sq), ha="center", va="center",
                fontsize=8, fontweight="bold")

        # Mark snakes and ladders
        if sq in snakes:
            ax.text(x + 0.45, y + 0.75, f"🐍→{snakes[sq]}", ha="center",
                    va="center", fontsize=6, color="red")
        elif sq in ladders:
            ax.text(x + 0.45, y + 0.75, f"🪜→{ladders[sq]}", ha="center",
                    va="center", fontsize=6, color="green")

    ax.set_xlim(-0.5, cols + 0.5)
    ax.set_ylim(-0.5, rows + 0.5)
    ax.set_aspect("equal")
    ax.axis("off")

    # Legend
    legend_patches = [
        mpatches.Patch(color="#81D4FA", label="Start"),
        mpatches.Patch(color="#FFD54F", label="Goal"),
        mpatches.Patch(color="#EF9A9A", label="Snake"),
        mpatches.Patch(color="#A5D6A7", label="Ladder"),
        mpatches.Patch(color="#F5F5F5", label="Normal"),
    ]
    ax.legend(handles=legend_patches, loc="upper right", fontsize=9)

    plt.tight_layout()
    path = os.path.join(output_dir, f"board_exp{experiment_id}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ========== Summary Table ==========

def print_summary_table(all_results):
    """Print a formatted comparison table."""
    print("\n" + "=" * 100)
    print("RESULTS SUMMARY TABLE")
    print("=" * 100)
    print(f"{'Experiment':<20} {'Algorithm':<10} {'Reward':>12} {'Avg Steps':>12} "
          f"{'Success %':>12} {'Min Steps':>12} {'BFS Opt':>10}")
    print("-" * 100)

    for exp_key in sorted(all_results.keys()):
        if not exp_key.startswith("experiment_"):
            continue
        exp_id = int(exp_key.split("_")[1])
        exp_data = all_results[exp_key]
        cfg = get_board_config(exp_id)
        bfs_steps = exp_data.get("BFS_optimal_steps", "N/A")

        for algo_name in ["DQN", "PPO", "A2C"]:
            if algo_name not in exp_data or "eval_results" not in exp_data[algo_name]:
                continue
            er = exp_data[algo_name]["eval_results"]
            print(
                f"{cfg['name']:<20} {algo_name:<10} "
                f"{er['mean_reward']:>10.2f}  "
                f"{er['mean_length']:>10.2f}  "
                f"{er['success_rate']*100:>10.1f}%  "
                f"{er['min_length']:>10}  "
                f"{str(bfs_steps):>10}"
            )
        print("-" * 100)

    print("=" * 100)


# ========== Main Visualization Pipeline ==========

def run_visualization(results_dir="c:/Vs code/smart_dice_rl/results"):
    """Generate all visualizations from saved results."""
    plots_dir = os.path.join(results_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    # Load results
    results_path = os.path.join(results_dir, "all_results.json")
    with open(results_path, "r") as f:
        all_results = json.load(f)

    print("\nGenerating visualizations...")

    # Training curves per experiment
    plot_training_curves(all_results, plots_dir)

    # Algorithm comparison bars
    plot_comparison_bars(all_results, plots_dir)

    # Dashboard
    plot_dashboard(all_results, plots_dir)

    # Board visualizations
    for exp_id in [1, 2, 3]:
        plot_board(exp_id, plots_dir)

    # Print summary
    print_summary_table(all_results)

    print(f"\nAll plots saved to: {plots_dir}")


if __name__ == "__main__":
    run_visualization()
