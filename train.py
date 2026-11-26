"""
Smart Dice Board Game - Training Script
=========================================
Trains three Deep Reinforcement Learning algorithms (DQN, PPO, A2C)
using Stable-Baselines3 on the Smart Dice Board Game environment.

Three DRL Algorithms Selected:
-------------------------------
1. DQN (Deep Q-Network) - Value-based, off-policy
   - Learns Q(s,a) function using a neural network
   - Uses experience replay buffer for sample efficiency
   - Epsilon-greedy exploration
   - Best for: discrete action spaces with need for sample efficiency

2. PPO (Proximal Policy Optimization) - Policy-based, on-policy
   - Actor-critic architecture with clipped surrogate objective
   - Prevents destructive large policy updates
   - Very stable training, works well out-of-the-box
   - Best for: general-purpose RL, stochastic environments

3. A2C (Advantage Actor-Critic) - Policy-based, on-policy
   - Synchronous actor-critic with advantage estimation
   - Lightweight and fast to train
   - Uses entropy bonus for exploration
   - Best for: fast baseline, comparison with PPO
"""

import os
import sys
import json
import time
import numpy as np
import warnings

warnings.filterwarnings("ignore")

from stable_baselines3 import DQN, PPO, A2C
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from environment import SmartDiceBoardGameEnv, make_env, get_board_config


# ========== Custom Training Callback ==========

class TrainingMetricsCallback(BaseCallback):
    """
    Custom callback to record training metrics per episode.
    Records: episode rewards, episode lengths, success rate.
    """

    def __init__(self, eval_env, eval_freq=500, n_eval_episodes=20, verbose=0):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes

        # Metrics storage (eval-level only to keep memory small)
        self.eval_points = []  # timesteps at which evaluations happened

        self.eval_rewards = []
        self.eval_lengths = []
        self.eval_success_rates = []

    def _on_step(self) -> bool:
        # Periodic evaluation
        if self.num_timesteps % self.eval_freq == 0:
            rewards, lengths, successes = self._evaluate()
            self.eval_points.append(self.num_timesteps)
            self.eval_rewards.append(np.mean(rewards))
            self.eval_lengths.append(np.mean(lengths))
            self.eval_success_rates.append(np.mean(successes))

            if self.verbose > 0:
                print(
                    f"  [Eval @ {self.num_timesteps} steps] "
                    f"Reward={np.mean(rewards):.1f} ± {np.std(rewards):.1f}, "
                    f"Length={np.mean(lengths):.1f}, "
                    f"Success={np.mean(successes)*100:.1f}%"
                )

        return True

    def _evaluate(self):
        """Run evaluation episodes and collect metrics."""
        rewards = []
        lengths = []
        successes = []

        for _ in range(self.n_eval_episodes):
            obs, info = self.eval_env.reset()
            episode_reward = 0
            episode_length = 0
            done = False

            while not done:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = self.eval_env.step(action)
                episode_reward += reward
                episode_length += 1
                done = terminated or truncated

            rewards.append(episode_reward)
            lengths.append(episode_length)
            successes.append(1.0 if terminated else 0.0)

        return rewards, lengths, successes

    def get_metrics(self):
        """Return all collected metrics as a dictionary."""
        return {
            "eval_points": self.eval_points,
            "eval_rewards": self.eval_rewards,
            "eval_lengths": self.eval_lengths,
            "eval_success_rates": self.eval_success_rates,
        }


# ========== Algorithm Configuration ==========

def get_algorithm_configs(board_size):
    """
    Return hyperparameter configurations for each algorithm.
    Adjusted based on board size for better convergence.
    """
    # Scale timesteps with board complexity
    if board_size <= 30:
        total_timesteps = 50_000
        eval_freq = 1000
    elif board_size <= 50:
        total_timesteps = 100_000
        eval_freq = 2000
    else:
        total_timesteps = 200_000
        eval_freq = 5000

    configs = {
        "DQN": {
            "algo_class": DQN,
            "policy": "MlpPolicy",
            "total_timesteps": total_timesteps,
            "eval_freq": eval_freq,
            "hyperparams": {
                "learning_rate": 1e-3,
                "buffer_size": 50_000,
                "learning_starts": 1000,
                "batch_size": 64,
                "gamma": 0.99,
                "exploration_fraction": 0.3,
                "exploration_final_eps": 0.05,
                "target_update_interval": 500,
                "train_freq": 4,
                "policy_kwargs": dict(net_arch=[128, 128]),
            },
        },
        "PPO": {
            "algo_class": PPO,
            "policy": "MlpPolicy",
            "total_timesteps": total_timesteps,
            "eval_freq": eval_freq,
            "hyperparams": {
                "learning_rate": 3e-4,
                "n_steps": 2048,
                "batch_size": 64,
                "n_epochs": 10,
                "gamma": 0.99,
                "gae_lambda": 0.95,
                "clip_range": 0.2,
                "ent_coef": 0.01,
                "policy_kwargs": dict(net_arch=[128, 128]),
            },
        },
        "A2C": {
            "algo_class": A2C,
            "policy": "MlpPolicy",
            "total_timesteps": total_timesteps,
            "eval_freq": eval_freq,
            "hyperparams": {
                "learning_rate": 7e-4,
                "n_steps": 5,
                "gamma": 0.99,
                "gae_lambda": 0.95,
                "ent_coef": 0.01,
                "vf_coef": 0.5,
                "max_grad_norm": 0.5,
                "policy_kwargs": dict(net_arch=[128, 128]),
            },
        },
    }

    return configs


# ========== Training Function ==========

def train_algorithm(algo_name, algo_config, experiment_id, output_dir, verbose=1):
    """
    Train a single algorithm on a specific board configuration.
    
    Returns:
        metrics: Dictionary of training metrics.
        model: Trained model.
    """
    cfg = get_board_config(experiment_id)
    print(f"\n{'='*60}")
    print(f"  Training {algo_name} on {cfg['name']}")
    print(f"  Timesteps: {algo_config['total_timesteps']:,}")
    print(f"{'='*60}")

    # Create training environment
    train_env = make_env(experiment_id)
    train_env = Monitor(train_env)

    # Create evaluation environment
    eval_env = make_env(experiment_id)

    # Initialize callback
    callback = TrainingMetricsCallback(
        eval_env=eval_env,
        eval_freq=algo_config["eval_freq"],
        n_eval_episodes=20,
        verbose=verbose,
    )

    # Create model
    AlgoClass = algo_config["algo_class"]
    model = AlgoClass(
        algo_config["policy"],
        train_env,
        verbose=0,
        **algo_config["hyperparams"],
    )

    # Train
    start_time = time.time()
    model.learn(
        total_timesteps=algo_config["total_timesteps"],
        callback=callback,
    )
    training_time = time.time() - start_time

    print(f"\n  Training completed in {training_time:.1f}s")

    # Save model
    model_path = os.path.join(output_dir, f"{algo_name}_exp{experiment_id}")
    model.save(model_path)
    print(f"  Model saved to {model_path}")

    # Get metrics
    metrics = callback.get_metrics()
    metrics["training_time"] = training_time
    metrics["algo_name"] = algo_name
    metrics["experiment_id"] = experiment_id

    # Save metrics (only eval-level data, not raw per-step data)
    compact_metrics = {
        "eval_points": metrics.get("eval_points", []),
        "eval_rewards": metrics.get("eval_rewards", []),
        "eval_lengths": metrics.get("eval_lengths", []),
        "eval_success_rates": metrics.get("eval_success_rates", []),
        "training_time": metrics.get("training_time", 0),
        "algo_name": metrics.get("algo_name", algo_name),
        "experiment_id": metrics.get("experiment_id", experiment_id),
    }
    metrics_path = os.path.join(output_dir, f"{algo_name}_exp{experiment_id}_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(compact_metrics, f, indent=2, default=str)

    # Cleanup
    train_env.close()
    eval_env.close()

    return metrics, model


# ========== Evaluation Function ==========

def evaluate_model(model, experiment_id, n_episodes=100, render=False):
    """
    Evaluate a trained model over multiple episodes.
    
    Returns:
        Dictionary with evaluation metrics.
    """
    env = make_env(experiment_id, render_mode="human" if render else None)

    rewards = []
    lengths = []
    successes = []
    action_distributions = {i: 0 for i in range(6)}

    for ep in range(n_episodes):
        obs, info = env.reset()
        episode_reward = 0
        episode_length = 0
        done = False

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            episode_length += 1
            action_distributions[int(action)] += 1
            done = terminated or truncated

        rewards.append(episode_reward)
        lengths.append(episode_length)
        successes.append(1.0 if terminated else 0.0)

    env.close()

    total_actions = sum(action_distributions.values())
    action_probs = {
        k: v / total_actions if total_actions > 0 else 0
        for k, v in action_distributions.items()
    }

    return {
        "mean_reward": np.mean(rewards),
        "std_reward": np.std(rewards),
        "mean_length": np.mean(lengths),
        "std_length": np.std(lengths),
        "success_rate": np.mean(successes),
        "min_length": np.min(lengths),
        "max_length": np.max(lengths),
        "action_distribution": action_probs,
    }


# ========== Main Training Pipeline ==========

def run_full_training(output_dir="c:/Vs code/smart_dice_rl/results"):
    """Run the complete training pipeline for all algorithms and configurations."""
    os.makedirs(output_dir, exist_ok=True)

    all_results = {}

    for experiment_id in [1, 2, 3]:
        cfg = get_board_config(experiment_id)
        print(f"\n{'#'*70}")
        print(f"#  EXPERIMENT {experiment_id}: {cfg['name']}")
        print(f"{'#'*70}")

        algo_configs = get_algorithm_configs(cfg["board_size"])
        exp_results = {}

        for algo_name in ["DQN", "PPO", "A2C"]:
            # Train
            metrics, model = train_algorithm(
                algo_name,
                algo_configs[algo_name],
                experiment_id,
                output_dir,
                verbose=1,
            )

            # Evaluate
            print(f"\n  Evaluating {algo_name}...")
            eval_results = evaluate_model(model, experiment_id, n_episodes=100)

            print(f"    Mean Reward:  {eval_results['mean_reward']:.2f} ± {eval_results['std_reward']:.2f}")
            print(f"    Mean Length:  {eval_results['mean_length']:.2f} ± {eval_results['std_length']:.2f}")
            print(f"    Success Rate: {eval_results['success_rate']*100:.1f}%")
            print(f"    Min/Max Length: {eval_results['min_length']}/{eval_results['max_length']}")

            exp_results[algo_name] = {
                "training_metrics": metrics,
                "eval_results": eval_results,
            }

        # BFS comparison
        env = make_env(experiment_id)
        path, actions = env.get_optimal_path_bfs()
        bfs_steps = len(actions) if actions else None
        print(f"\n  BFS Optimal Path Length: {bfs_steps} moves")
        exp_results["BFS_optimal_steps"] = bfs_steps
        env.close()

        all_results[f"experiment_{experiment_id}"] = exp_results

    # Save all results
    results_path = os.path.join(output_dir, "all_results.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nAll results saved to {results_path}")

    return all_results


if __name__ == "__main__":
    results = run_full_training()
