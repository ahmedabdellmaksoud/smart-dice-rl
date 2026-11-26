"""
Smart Dice Board Game - Deep Reinforcement Learning Project
=============================================================
Main entry point that runs the complete pipeline:
1. Validates the custom Gymnasium environment
2. Trains three DRL algorithms (DQN, PPO, A2C) using Stable-Baselines3
3. Evaluates and compares results across 3 board configurations
4. Generates visualizations and comparison plots
5. Demonstrates the trained agents playing the game

Usage:
    python main.py                  # Run full pipeline
    python main.py --train-only     # Only train (skip visualization)
    python main.py --visualize-only # Only generate plots from saved results
    python main.py --demo           # Demo trained agents playing

=============================================================
WHY THESE THREE ALGORITHMS?
=============================================================

1. DQN (Deep Q-Network) — VALUE-BASED, OFF-POLICY
   -----------------------------------------------
   IDEA: DQN approximates the optimal action-value function Q*(s,a)
   using a deep neural network. It learns "how valuable is taking
   action a in state s?" For each state, it outputs Q-values for all
   6 possible dice actions and picks the one with the highest value.
   
   KEY INNOVATIONS:
   - Experience Replay Buffer: Stores past (s,a,r,s') transitions and
     samples random mini-batches for training, breaking temporal correlation.
   - Target Network: A separate slowly-updated copy of the Q-network
     that stabilizes training targets.
   - Epsilon-Greedy Exploration: Starts exploring randomly and gradually
     shifts to exploiting learned Q-values.
   
   WHY SELECTED: DQN is the foundational Deep RL algorithm for discrete
   action spaces. Its off-policy nature and replay buffer make it highly
   sample-efficient — critical for board games where each episode provides
   limited data. It directly learns which dice value to choose in each
   position, making it naturally suited to our deterministic dice game.

2. PPO (Proximal Policy Optimization) — POLICY-BASED, ON-POLICY
   ---------------------------------------------------------------
   IDEA: PPO directly learns a policy π(a|s) — a probability distribution
   over dice actions given the current board position. Instead of learning
   values and deriving a policy, it optimizes the policy itself using
   gradient ascent on expected returns.
   
   KEY INNOVATIONS:
   - Clipped Surrogate Objective: Prevents the policy from changing too
     drastically in a single update. The loss function clips the probability
     ratio between old and new policies, ensuring stable learning.
   - Advantage Estimation (GAE): Uses Generalized Advantage Estimation to
     balance bias and variance when computing how much better an action
     was compared to the average.
   - Actor-Critic Architecture: Uses a shared neural network with two heads:
     the actor (policy) and the critic (value estimator).
   
   WHY SELECTED: PPO is the most widely-used modern RL algorithm due to
   its exceptional training stability and minimal hyperparameter tuning.
   It provides a strong contrast to DQN's value-based approach. Its
   ability to handle stochastic environments makes it ideal for the
   optional random-dice extension.

3. A2C (Advantage Actor-Critic) — POLICY-BASED, ON-POLICY
   ----------------------------------------------------------
   IDEA: A2C is a synchronous version of Asynchronous Advantage Actor-Critic
   (A3C). Like PPO, it uses an actor-critic architecture, but with a simpler
   update rule — vanilla policy gradient with advantage baseline subtraction.
   
   KEY INNOVATIONS:
   - Advantage Function: A(s,a) = Q(s,a) - V(s). Tells the agent how much
     better action a is compared to the average action from state s. This
     reduces variance in policy gradient estimates.
   - Entropy Regularization: Adds an entropy bonus to the loss to encourage
     exploration and prevent premature convergence to suboptimal policies.
   - Synchronous Updates: Multiple environments can run in parallel, and
     gradients are averaged for more stable updates.
   
   WHY SELECTED: A2C serves as a lightweight policy-gradient baseline.
   Comparing it with PPO reveals the importance of PPO's clipping mechanism
   for training stability. A2C is faster per iteration than PPO (fewer
   epochs per rollout), so it shows the speed-vs-stability tradeoff. It
   also completes our comparison across the three major DRL paradigms:
   pure value-based (DQN), stable policy optimization (PPO), and basic
   actor-critic (A2C).

=============================================================
ALGORITHM COMPARISON FRAMEWORK
=============================================================

| Feature          | DQN             | PPO             | A2C             |
|------------------|-----------------|-----------------|-----------------|
| Type             | Value-based     | Policy-based    | Policy-based    |
| On/Off Policy    | Off-policy      | On-policy       | On-policy       |
| Sample Efficiency| HIGH (replay)   | LOW-MED         | LOW-MED         |
| Stability        | Moderate        | HIGH (clipping) | Low-Moderate    |
| Speed            | Slower          | Moderate        | FAST            |
| Exploration      | ε-greedy        | Entropy-based   | Entropy-based   |
| Best For         | Sample-limited  | General purpose | Fast baseline   |
=============================================================
"""

import os
import sys
import argparse
import numpy as np
import warnings
warnings.filterwarnings("ignore")


def validate_environment():
    """Step 1: Validate the custom environment."""
    from stable_baselines3.common.env_checker import check_env
    from environment import make_env, get_board_config

    print("\n" + "=" * 60)
    print("  STEP 1: Environment Validation")
    print("=" * 60)

    for exp_id in [1, 2, 3]:
        cfg = get_board_config(exp_id)
        env = make_env(exp_id)

        print(f"\n  Experiment {exp_id}: {cfg['name']}")
        print(f"    Board Size:  {cfg['board_size']}")
        print(f"    Snakes:      {cfg['snakes']}")
        print(f"    Ladders:     {cfg['ladders']}")

        check_env(env, warn=True)
        print(f"    ✓ Gymnasium environment check PASSED")

        # BFS optimal path
        path, actions = env.get_optimal_path_bfs()
        if path:
            print(f"    ✓ BFS optimal path: {len(actions)} moves")
        else:
            print(f"    ✗ No BFS path found")

        # Quick random policy test
        obs, info = env.reset()
        total_reward = 0
        steps = 0
        for _ in range(200):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            steps += 1
            if terminated or truncated:
                break
        print(f"    Random policy: {steps} steps, reward={total_reward:.1f}")
        env.close()

    print("\n  ✓ All environments validated successfully!\n")


def demo_agents(results_dir="c:/Vs code/smart_dice_rl/results"):
    """Step 4: Demonstrate trained agents playing."""
    from stable_baselines3 import DQN, PPO, A2C
    from environment import make_env, get_board_config

    print("\n" + "=" * 60)
    print("  STEP 4: Agent Demonstration")
    print("=" * 60)

    algo_classes = {"DQN": DQN, "PPO": PPO, "A2C": A2C}

    for exp_id in [1, 2, 3]:
        cfg = get_board_config(exp_id)
        print(f"\n{'─'*50}")
        print(f"  Board: {cfg['name']}")
        print(f"{'─'*50}")

        for algo_name, AlgoClass in algo_classes.items():
            model_path = os.path.join(results_dir, f"{algo_name}_exp{exp_id}.zip")
            if not os.path.exists(model_path):
                print(f"  {algo_name}: Model not found, skipping.")
                continue

            model = AlgoClass.load(model_path)
            env = make_env(exp_id)

            # Play one game
            obs, info = env.reset()
            positions = [1]
            actions_taken = []
            total_reward = 0
            done = False

            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                positions.append(info["position"])
                actions_taken.append(int(action) + 1)
                done = terminated or truncated

            status = "WON!" if terminated else "Truncated"
            print(f"\n  {algo_name} Agent ({status}):")
            print(f"    Moves:    {len(actions_taken)}")
            print(f"    Reward:   {total_reward:.1f}")
            print(f"    Path:     {' → '.join(map(str, positions[:20]))}"
                  f"{'...' if len(positions) > 20 else ''}")
            print(f"    Dice:     {actions_taken[:20]}"
                  f"{'...' if len(actions_taken) > 20 else ''}")

            env.close()


def main():
    parser = argparse.ArgumentParser(
        description="Smart Dice Board Game - Deep RL Project"
    )
    parser.add_argument("--train-only", action="store_true",
                       help="Only train models (skip visualization)")
    parser.add_argument("--visualize-only", action="store_true",
                       help="Only generate plots from saved results")
    parser.add_argument("--demo", action="store_true",
                       help="Demo trained agents playing")
    parser.add_argument("--validate", action="store_true",
                       help="Only validate environments")
    args = parser.parse_args()

    results_dir = "c:/Vs code/smart_dice_rl/results"
    os.makedirs(results_dir, exist_ok=True)

    if args.validate:
        validate_environment()
        return

    if args.demo:
        demo_agents(results_dir)
        return

    if args.visualize_only:
        from visualize import run_visualization
        run_visualization(results_dir)
        return

    # Full pipeline
    print("\n" + "#" * 70)
    print("#" + " " * 15 + "SMART DICE BOARD GAME" + " " * 15 + "#")
    print("#" + " " * 10 + "Deep Reinforcement Learning Project" + " " * 10 + "#")
    print("#" + " " * 70 + "#" if False else "#" * 70)

    # Step 1: Validate environments
    validate_environment()

    # Step 2: Train all algorithms
    from train import run_full_training
    all_results = run_full_training(results_dir)

    # Step 3: Generate visualizations
    if not args.train_only:
        from visualize import run_visualization
        run_visualization(results_dir)

    # Step 4: Demo
    demo_agents(results_dir)

    print("\n" + "=" * 70)
    print("  PROJECT COMPLETE!")
    print(f"  Results: {results_dir}")
    print(f"  Plots:   {os.path.join(results_dir, 'plots')}")
    print("=" * 70)


if __name__ == "__main__":
    main()
