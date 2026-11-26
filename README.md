# Smart Dice Board Game — Deep Reinforcement Learning Course Project

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-1.4.0-brightgreen.svg)](https://gymnasium.farama.org/)
[![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-2.9.2-orange.svg)](https://stable-baselines3.readthedocs.io/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)

An intelligent agent that learns to play and solve **The Smart Dice Board Game** (a strategic variant of Snakes and Ladders) using Deep Reinforcement Learning (DRL). Implemented with custom **Farama Gymnasium** environments and **Stable-Baselines3**.

---

## 🎲 1. Problem Formulation & Game Environment

The game is played on a board with $N$ numbered squares (from 1 to $N$).
The agent starts at square 1 and aims to reach square $N$.

Unlike traditional Snakes and Ladders where dice rolls are pure chance, in the core controllable formulation the **agent deliberately selects the dice outcome (1 through 6)** as its action.
- **Ladders:** Move the agent forward to a higher-numbered square.
- **Snakes:** Slide the agent backward to a lower-numbered square.
- **Boundaries:** Moves beyond the final square $N$ are invalid and heavily penalized.

### Markov Decision Process (MDP) Modeling
- **State Space ($S$):** Current board position $s \in \{1, 2, \ldots, N\}$.
- **Action Space ($A$):** Discrete dice selection $a \in \{0, 1, 2, 3, 4, 5\}$ corresponding to dice values $\{1, 2, 3, 4, 5, 6\}$.
- **Reward Function ($R$):**
  - Reach final square ($N$): **+100**
  - Land on a ladder: **+20**
  - Land on a normal square: **-1**
  - Land on a snake: **-20**
  - Invalid move exceeding $N$: **-10** (agent remains in place)
- **Transition Function ($P$):** Deterministic transition based on $s' = s + \text{dice}$, immediately followed by snake or ladder resolution if applicable.

---

## 🧠 2. Deep Reinforcement Learning Algorithms

We implemented and compared three fundamentally distinct DRL paradigms:

### 1. DQN (Deep Q-Network) — *Value-Based, Off-Policy*
- **Core Concept:** Approximates the optimal action-value function $Q^*(s, a)$ using a deep neural network. For any state, it estimates expected cumulative rewards for all 6 dice actions.
- **Key Mechanisms:**
  - **Experience Replay Buffer:** Stores $(s, a, r, s')$ tuples and samples uniformly to eliminate temporal correlation.
  - **Target Network:** Separate parameter weights updated periodically to stabilize Bellman optimality targets.
  - **$\epsilon$-Greedy Exploration:** Transitions from exploratory random actions to greedy policy exploitation.
- **Why Selected:** DQN is the benchmark value-based method for discrete action spaces. Its off-policy data reuse maximizes sample efficiency.

### 2. PPO (Proximal Policy Optimization) — *Policy-Based Actor-Critic, On-Policy*
- **Core Concept:** Directly learns a parameterized stochastic policy $\pi_\theta(a|s)$ using policy gradient ascent while constraining policy updates.
- **Key Mechanisms:**
  - **Clipped Surrogate Objective:** Restricts ratio $r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{old}}(a_t|s_t)}$ within $[1-\epsilon, 1+\epsilon]$ to prevent destructive policy collapse.
  - **Generalized Advantage Estimation (GAE):** Blends multi-step returns to minimize variance while bounding bias.
- **Why Selected:** Industry standard for training stability and robustness across stochastic or complex board topologies without fragile hyperparameter tuning.

### 3. A2C (Advantage Actor-Critic) — *Policy-Based Actor-Critic, On-Policy*
- **Core Concept:** Synchronous version of A3C executing actor (policy) and critic (value function) optimization with an advantage baseline $A(s, a) = Q(s, a) - V(s)$.
- **Key Mechanisms:**
  - **Advantage Baseline:** Subtracts state value $V(s)$ to reduce gradient variance.
  - **Entropy Regularization:** Penalizes low-entropy action distributions to maintain exploration.
- **Why Selected:** Provides a fast, lightweight baseline to evaluate policy gradients without PPO's surrogate clipping overhead.

---

## 📊 3. Experiments & Results

We evaluated all three algorithms across three board configurations with increasing difficulty:

| Configuration | Board Size | Snakes | Ladders | BFS Shortest Path |
|:---:|:---:|:---:|:---:|:---:|
| **Experiment 1 (Small)** | 30 | 3 | 3 | **3 moves** |
| **Experiment 2 (Medium)** | 50 | 5 | 5 | **4 moves** |
| **Experiment 3 (Large)** | 100 | 8 | 8 | **6 moves** |

### Evaluation Summary

| Experiment | Algorithm | Mean Reward | Avg Moves | Success Rate | BFS Optimal Moves |
|:---|:---|:---:|:---:|:---:|:---:|
| **Exp 1 (30 sq)** | **DQN** | **140.0** | **3.0** | **100%** | **3** |
| | PPO | 96.0 | 3.0 | 100% | 3 |
| | A2C | 96.0 | 3.0 | 100% | 3 |
| **Exp 2 (50 sq)** | DQN | 132.0 | 13.0 | 100% | 4 |
| | **PPO** | **160.0** | **4.0** | **100%** | **4** |
| | **A2C** | **160.0** | **4.0** | **100%** | **4** |
| **Exp 3 (100 sq)** | DQN | -1389.0 | 500.0 (truncated) | 0% | 6 |
| | **PPO** | **153.0** | 13.0 | **100%** | **6** |
| | **A2C** | **154.0** | 12.0 | **100%** | **6** |

### Optimal Paths Discovered by Agents
- **Small Board (30 sq):** $1 \xrightarrow{+4} 5 \text{ (ladder to 15)} \xrightarrow{+3} 18 \text{ (ladder to 26)} \xrightarrow{+4} 30$ (**3 moves - matches BFS**)
- **Medium Board (50 sq):** $1 \xrightarrow{+5} 6 \text{ (ladder to 22)} \xrightarrow{+2} 24 \text{ (ladder to 38)} \xrightarrow{+2} 40 \text{ (ladder to 48)} \xrightarrow{+2} 50$ (**4 moves - matches BFS**)
- **Large Board (100 sq):** Chain through ladders $4 \to 14$, $21 \to 42$, $28 \to 76$, and $80 \to 99$ to reach 100 in minimal moves.

---

## 🔍 4. Key Findings & BFS vs. RL Comparison

1. **Why use Reinforcement Learning if BFS finds the shortest path?**
   - For a fixed, deterministic board with known transitions, BFS/Dijkstra is optimal and computationally cheaper.
   - However, **BFS fails when:**
     - Dice outcomes are stochastic (traditional random dice game).
     - Snake and ladder positions are dynamic or change between episodes.
     - State transitions or opponent moves are non-deterministic.
   - RL models learn generalized policies that can adapt under stochasticity, partial observability, or multi-agent competition.

2. **Algorithm Comparison:**
   - **DQN** excels on small boards where state-action spaces are compact, discovering the exact shortest path with high sample efficiency. On 100-square boards with deep snake traps, DQN can struggle with sparse credit assignment and exploration.
   - **PPO & A2C** demonstrate superior stability on medium and large boards, consistently avoiding snake loops and reaching the goal with 100% reliability.

---

## 📁 5. Repository Structure

```
smart_dice_rl/
├── environment.py       # Custom Gymnasium environment implementation
├── train.py             # SB3 training script for DQN, PPO, A2C + callbacks
├── visualize.py         # Matplotlib scripts generating comparison plots & dashboard
├── main.py              # CLI entry point to validate, train, evaluate & demo
├── results/
│   ├── all_results.json # Full numerical metrics across all experiments
│   ├── *_exp*.zip       # Trained model weights (DQN, PPO, A2C)
│   ├── *_metrics.json   # Step-by-step training evaluation logs
│   └── plots/           # Generated graphs & visualizations
│       ├── algorithm_comparison.png
│       ├── dashboard.png
│       ├── board_exp1.png, board_exp2.png, board_exp3.png
│       └── training_curves_exp*.png
└── README.md
```

---

## 🚀 6. Installation & Usage

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/ahmedabdellmaksoud/smart-dice-rl.git
cd smart-dice-rl
pip install gymnasium stable-baselines3 torch numpy matplotlib pandas seaborn
```

### 2. Validate Environment
```bash
python main.py --validate
```

### 3. Run Agent Demonstration
```bash
python main.py --demo
```

### 4. Train Models
```bash
python main.py --train-only
```

### 5. Generate Visualizations
```bash
python main.py --visualize-only
```

---

## 📜 7. Authors & Acknowledgements
- Developed for Reinforcement Learning Course Project.
- Frameworks: [Farama Gymnasium](https://gymnasium.farama.org/), [Stable-Baselines3](https://stable-baselines3.readthedocs.io/).
