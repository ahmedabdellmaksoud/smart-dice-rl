"""
Smart Dice Board Game - Custom Gymnasium Environment
=====================================================
A Snakes & Ladders board game environment following the Gymnasium API.

The agent starts at square 1 and aims to reach square N.
At each turn, the agent selects a dice value (1-6) and moves forward.
Landing on a ladder moves the agent to a higher square.
Landing on a snake moves the agent to a lower square.
Moves beyond the final square are invalid and penalized.

This environment is formulated as an MDP:
- State Space: S = {1, 2, ..., N}  (current position)
- Action Space: A = {0, 1, 2, 3, 4, 5}  (representing dice values 1-6)
- Deterministic transitions (agent chooses dice outcome)
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import random


class SmartDiceBoardGameEnv(gym.Env):
    """
    Custom Gymnasium environment for the Smart Dice Board Game.
    
    The agent chooses a dice value (1-6) as its action and moves forward
    on a board with snakes and ladders.
    """
    metadata = {"render_modes": ["human", "ansi"], "render_fps": 4}

    def __init__(
        self,
        board_size=30,
        snakes=None,
        ladders=None,
        num_snakes=3,
        num_ladders=3,
        max_steps=200,
        render_mode=None,
        random_seed=None,
    ):
        """
        Args:
            board_size: Number of squares on the board (N).
            snakes: Dict mapping snake head -> snake tail positions.
                    If None, randomly generated.
            ladders: Dict mapping ladder bottom -> ladder top positions.
                     If None, randomly generated.
            num_snakes: Number of snakes to generate (if snakes=None).
            num_ladders: Number of ladders to generate (if ladders=None).
            max_steps: Maximum steps per episode (truncation limit).
            render_mode: 'human' or 'ansi' for rendering.
            random_seed: Seed for reproducible board generation.
        """
        super().__init__()

        self.board_size = board_size
        self.max_steps = max_steps
        self.render_mode = render_mode

        # Generate or use provided snakes and ladders
        if snakes is not None and ladders is not None:
            self.snakes = snakes
            self.ladders = ladders
        else:
            self.snakes, self.ladders = self._generate_board(
                board_size, num_snakes, num_ladders, random_seed
            )

        # Action space: dice values 0-5 (representing 1-6)
        self.action_space = spaces.Discrete(6)

        # Observation space: position on board [0, board_size]
        # We use Box so SB3 can process it with MlpPolicy
        self.observation_space = spaces.Box(
            low=np.float32(0), high=np.float32(board_size), shape=(1,), dtype=np.float32
        )

        # Internal state
        self.position = 1  # Start at square 1
        self.steps = 0
        self.episode_reward = 0

    def _generate_board(self, board_size, num_snakes, num_ladders, seed=None):
        """Generate random snake and ladder positions."""
        rng = random.Random(seed)
        
        # Available squares (exclude start=1 and goal=board_size)
        available = list(range(2, board_size))
        rng.shuffle(available)

        snakes = {}
        ladders = {}
        used = set()

        # Generate ladders (bottom -> top, bottom < top)
        for _ in range(num_ladders):
            candidates = [s for s in available if s not in used]
            if len(candidates) < 2:
                break
            bottom = rng.choice([c for c in candidates if c < board_size - 1])
            used.add(bottom)
            top = rng.randint(bottom + 1, board_size - 1)
            ladders[bottom] = top

        # Generate snakes (head -> tail, head > tail)
        for _ in range(num_snakes):
            candidates = [s for s in available if s not in used]
            if len(candidates) < 2:
                break
            head = rng.choice([c for c in candidates if c > 2])
            used.add(head)
            tail = rng.randint(2, head - 1)
            snakes[head] = tail

        return snakes, ladders

    def reset(self, seed=None, options=None):
        """Reset the environment to the starting state."""
        super().reset(seed=seed)
        self.position = 1
        self.steps = 0
        self.episode_reward = 0
        return self._get_obs(), self._get_info()

    def step(self, action):
        """
        Execute one step in the environment.
        
        Args:
            action: Dice value (0-5, representing 1-6).
            
        Returns:
            observation, reward, terminated, truncated, info
        """
        self.steps += 1
        dice_value = int(action) + 1  # Convert 0-5 to 1-6
        target = self.position + dice_value

        reward = 0.0
        terminated = False
        truncated = False
        event = "normal"

        # Check if move goes beyond board
        if target > self.board_size:
            # Invalid move: penalize and stay in place
            reward = -10.0
            event = "invalid"
        elif target == self.board_size:
            # Reached the goal!
            self.position = target
            reward = 100.0
            terminated = True
            event = "goal"
        else:
            self.position = target
            # Check for snake
            if self.position in self.snakes:
                old_pos = self.position
                self.position = self.snakes[self.position]
                reward = -20.0
                event = f"snake ({old_pos}->{self.position})"
            # Check for ladder
            elif self.position in self.ladders:
                old_pos = self.position
                self.position = self.ladders[self.position]
                reward = 20.0
                event = f"ladder ({old_pos}->{self.position})"
            else:
                reward = -1.0
                event = "normal"

        # Check for truncation (max steps exceeded)
        if self.steps >= self.max_steps and not terminated:
            truncated = True

        self.episode_reward += reward

        info = self._get_info()
        info["event"] = event
        info["dice_value"] = dice_value

        if self.render_mode == "human":
            self.render()

        return self._get_obs(), reward, terminated, truncated, info

    def _get_obs(self):
        """Return the current observation (raw position)."""
        return np.array([self.position], dtype=np.float32)

    def _get_info(self):
        """Return auxiliary info about the current state."""
        return {
            "position": self.position,
            "steps": self.steps,
            "episode_reward": self.episode_reward,
            "snakes": self.snakes,
            "ladders": self.ladders,
        }

    def render(self):
        """Render the current board state."""
        if self.render_mode == "human" or self.render_mode == "ansi":
            board_str = self._render_board()
            if self.render_mode == "human":
                print(board_str)
            return board_str
        return None

    def _render_board(self):
        """Create a string representation of the board."""
        lines = []
        lines.append(f"\n{'='*50}")
        lines.append(f"  SMART DICE BOARD GAME  |  Board Size: {self.board_size}")
        lines.append(f"{'='*50}")
        lines.append(f"  Position: {self.position}/{self.board_size}  |  Step: {self.steps}")
        lines.append(f"  Snakes:  {self.snakes}")
        lines.append(f"  Ladders: {self.ladders}")
        lines.append(f"{'='*50}")

        # Draw a simple board representation
        cols = min(10, self.board_size)
        for row_start in range(1, self.board_size + 1, cols):
            row_end = min(row_start + cols - 1, self.board_size)
            cells = []
            for sq in range(row_start, row_end + 1):
                if sq == self.position:
                    cells.append(f"[*{sq:2d}*]")
                elif sq in self.snakes:
                    cells.append(f"[S{sq:2d} ]")
                elif sq in self.ladders:
                    cells.append(f"[L{sq:2d} ]")
                elif sq == self.board_size:
                    cells.append(f"[G{sq:2d} ]")
                else:
                    cells.append(f"[ {sq:2d} ]")
            lines.append("  " + " ".join(cells))

        lines.append(f"{'='*50}\n")
        return "\n".join(lines)

    def get_optimal_path_bfs(self):
        """
        Find the optimal (shortest) path using BFS.
        Used for comparison with the RL-learned policy.
        
        Returns:
            path: List of positions from start to goal.
            actions: List of dice values taken.
        """
        from collections import deque

        # BFS from position 1 to position board_size
        queue = deque([(1, [], [])])  # (position, path, actions)
        visited = {1}

        while queue:
            pos, path, actions = queue.popleft()

            for dice in range(1, 7):
                target = pos + dice
                if target > self.board_size:
                    continue

                # Apply snakes/ladders
                final_pos = target
                if final_pos in self.snakes:
                    final_pos = self.snakes[final_pos]
                if final_pos in self.ladders:
                    final_pos = self.ladders[final_pos]

                if final_pos == self.board_size:
                    return path + [pos, final_pos], actions + [dice]

                if final_pos not in visited:
                    visited.add(final_pos)
                    queue.append((final_pos, path + [pos], actions + [dice]))

        return None, None  # No path found


# ========== Board Configurations for Experiments ==========

def get_board_config(experiment_id):
    """
    Return board configuration for a specific experiment.
    
    Experiment 1: Board=30,  Snakes=3, Ladders=3
    Experiment 2: Board=50,  Snakes=5, Ladders=5
    Experiment 3: Board=100, Snakes=8, Ladders=8
    """
    configs = {
        1: {
            "board_size": 30,
            "snakes": {12: 3, 22: 8, 27: 14},
            "ladders": {5: 15, 10: 20, 18: 26},
            "max_steps": 150,
            "name": "Small Board (30 squares, 3S/3L)",
        },
        2: {
            "board_size": 50,
            "snakes": {17: 4, 28: 9, 35: 12, 42: 20, 47: 30},
            "ladders": {6: 22, 14: 32, 24: 38, 33: 44, 40: 48},
            "max_steps": 250,
            "name": "Medium Board (50 squares, 5S/5L)",
        },
        3: {
            "board_size": 100,
            "snakes": {
                16: 6, 32: 10, 48: 26, 56: 19, 62: 38,
                72: 51, 88: 44, 95: 75
            },
            "ladders": {
                4: 14, 9: 31, 21: 42, 28: 76, 36: 65,
                51: 67, 71: 91, 80: 99
            },
            "max_steps": 500,
            "name": "Large Board (100 squares, 8S/8L)",
        },
    }

    if experiment_id not in configs:
        raise ValueError(f"Unknown experiment_id: {experiment_id}. Use 1, 2, or 3.")

    cfg = configs[experiment_id]
    return cfg


def make_env(experiment_id, render_mode=None):
    """Create an environment for the given experiment configuration."""
    cfg = get_board_config(experiment_id)
    env = SmartDiceBoardGameEnv(
        board_size=cfg["board_size"],
        snakes=cfg["snakes"],
        ladders=cfg["ladders"],
        max_steps=cfg["max_steps"],
        render_mode=render_mode,
    )
    return env


if __name__ == "__main__":
    # Quick test of the environment
    from stable_baselines3.common.env_checker import check_env

    print("Testing all three board configurations...\n")
    for exp_id in [1, 2, 3]:
        cfg = get_board_config(exp_id)
        print(f"Experiment {exp_id}: {cfg['name']}")

        env = make_env(exp_id, render_mode="ansi")
        
        # Validate environment
        check_env(env, warn=True)
        print(f"  ✓ Environment check passed!")

        # Run a quick random episode
        obs, info = env.reset()
        total_reward = 0
        for step in range(50):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            if terminated or truncated:
                break

        print(f"  Random episode: {info['steps']} steps, reward={total_reward:.1f}, "
              f"pos={info['position']}, done={terminated}")

        # Find optimal path using BFS
        path, actions = env.get_optimal_path_bfs()
        if path:
            print(f"  BFS optimal path: {len(actions)} moves")
            print(f"    Path: {path}")
            print(f"    Actions: {actions}")
        print()

    # Render one board
    env = make_env(1, render_mode="human")
    env.reset()
    env.render()
