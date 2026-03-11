# Mancala Deep Q-Learning

A Double DQN agent that learns to play Mancala through self-play, trained entirely from scratch with no human game data or handcrafted heuristics.

## Results

After approximately 186 minutes of training (~323 million state transitions), the agent demonstrates multi-move strategic planning including chaining free turns and setting up captures. A detailed move-by-move analysis of a sample game is documented in [`model_analysis/analysis.md`](model_analysis/analysis.md), showing the model's ability to identify and execute an eight-move sequence that chains free turns into a large capture.

![Ply 7, start of an 8-move chain](model_analysis/seed_1618/ply07.png)

## Project Structure

| File | Description |
|---|---|
| `mancala_env.py` | Mancala environment simulating many games in parallel |
| `mancala_util.py` | Bit-encoding utilities for board state representation |
| `train_dql.py` | Double DQN training loop with self-play and opponent pool |
| `mancala_renderer.py` | Interactive board renderer via pyglet |
| `test_mancala.py` | pytest suite validating environment correctness |
| `model_analysis/` | Documented analysis of trained model behavior |

## Environment

### Parallel Simulation

`MancalaMultiEnv` runs any number of Mancala games simultaneously in a single `step()` call. Each game is independently tracked with its own board state, turn counter, and stone total. Terminal games are automatically reset with new random initial positions, keeping all game slots active at all times.

### Generalized Rules

The environment is parameterized by `num_players` and `slots_per_side`, generalizing beyond the standard 2-player, 6-pit Mancala:

- **Sowing** distributes stones counter-clockwise, entering the active player's kalah (store) but skipping all opponents' kalahs.
- **Free turns** are granted when the last stone lands in the active player's own kalah.
- **Captures** occur when the last stone lands in an empty pit on the active player's side. In games of 3+ players, stones are captured from the corresponding opposite pit of every opponent row simultaneously using alternating orientation logic.
- **Sweep rule:** when any player's pits are entirely empty, all remaining pit stones are swept into their respective players' kalahs and the game ends.
- **Terminal condition:** a game ends when any single player's kalah contains at least `1/num_players + 1` of the total number of stones on the board.

### State Representation

Each pit's stone count (0–63) is encoded as a 6-bit little-endian binary expansion, producing a state tensor of shape `(num_games, num_players, slots_per_side, 6)`. The state is always shifted so that the current player's row appears as row 0, enabling a single shared network to play as any player.

## Training Algorithm

### Double DQN

The agent uses Double DQN to reduce overestimation bias: the **online network** selects the best next action, and a periodically synced **target network** evaluates its Q-value:

```
target = reward + gamma * Q_target(s', argmax Q_online(s', a)) * (1 - done)
```

The network architecture is a simple MLP: `Linear(84, 256) → ReLU → Linear(256, 256) → ReLU → Linear(256, 6)`.

### Self-Play with Opponent Pool

Rather than training against itself live (which keeps both sides equally strong and provides no gradient signal), the agent trains against **frozen snapshots** of its past self:

- The learner is always absolute player 0.
- Every N steps (default 10,000), the current network weights are saved to a snapshot pool (capped at a configurable size, default 10).
- A random snapshot from the pool is loaded as the opponent, providing a stable training target.
- The opponent plays greedily (no exploration), while the learner uses epsilon-greedy exploration.

This allows win rate against the pool to serve as a meaningful measure of improvement.

### Transition Collection

Both players' transitions are stored in the replay buffer to maximize data throughput. However, because the state is rotated to the current player's perspective, consecutive environment steps alternate viewpoints. Naively storing `(s, a, s')` would pair a state from one player's perspective with a next-state from the opponent's perspective, requiring an unstable sign-flip correction.

Instead, each player maintains a **pending transition buffer**. When a player moves, their state and action are held pending. The transition is only completed — and pushed to the replay buffer — when that same player's turn comes around again (providing `s'` from their own perspective) or when the game terminates. This ensures every `(s, a, r, s')` tuple is perspective-consistent.

### Illegal Move Masking

The network outputs Q-values for all 6 pit actions, but pits with zero stones are illegal moves. Masking is applied in two places:

1. **Action selection:** illegal actions are set to `-inf` before `argmax`, so the agent never selects an empty pit during play.
2. **Target computation:** critically, the same masking is applied when computing the Double DQN target's `argmax` over the next state. Without this, the network can assign arbitrarily high Q-values to illegal actions (since no training sample ever corrects them), and those phantom values leak into the targets via the unmasked `argmax`, causing a feedback loop that explodes the loss. The valid move mask is derived directly from the bit-encoded next-state tensor by checking whether any of a pit's 6 bits are non-zero.

### Reward Shaping

Terminal rewards are +1 for a win and -1 for a loss. To accelerate early convergence, a small shaping reward of `0.02 * (kalah_after - kalah_before)` is added to non-terminal transitions, giving the network immediate feedback for capturing stones. The scale is small enough (roughly 50 captured stones ≈ 1.0, comparable to a win) that terminal win/loss signals dominate in the long run, allowing the agent to still learn strategies like exploiting the sweep rule even when they sacrifice short-term stone count.

### Checkpointing and Resumption

Training runs are saved under `checkpoints/<YYYYMMDDHHmmSS>/`, with periodic checkpoints containing the online network, target network, optimizer state, and opponent pool. Training can be resumed from any checkpoint with `--resume`, which restores all state and continues for the specified number of additional steps in a new timestamped run directory.

## Testing

The environment's simulation logic is validated with pytest, covering both standard 2-player and more generalized 3-player configurations:

```bash
pytest test_mancala.py -v
```

Test coverage includes:
- **Sowing mechanics** — stone distribution, source pit emptying, stone conservation, wrapping across rows, opponent kalah skipping
- **Free turns** — kalah landing detection, sweep cancellation
- **Captures** — empty pit landing, opposite pit calculation with alternating row orientations, multi-opponent capture in 3-player games, edge cases (non-empty landing, self-only capture rejection)
- **Sweep rule** — triggered by own or opponent row depletion, stone conservation through sweeps, terminal detection after sweep
- **Turn rotation** — correct cycling through 2 and 3 players, free turn preservation
- **Perspective rotation** — state tensor correctly reflects the current player's viewpoint for all player indices
- **Stress tests** — hundreds of random steps across batched games with no crashes
- **Event system** — `Sow`, `Capture`, and `FullSweep` events emitted per step when `produce_events=True`

## Usage

```bash
# Train from scratch
python train_dql.py \
  --num-games 1024 \
  --total-steps 500000 \
  --batch-size 1024 \
  --buffer-size 1000000 \
  --lr 3e-4 \
  --eps-decay-steps 5000000 \
  --target-sync 1000 \
  --snapshot-interval 10000 \
  --pool-size 10

# Resume from a checkpoint
python train_dql.py --resume checkpoints/20260309113705/checkpoint_50000.pt --total-steps 200000

# Command that generated the snapshot models in checkpoints/20260309113705/
python train_dql.py --total-steps 500000 --log-every 1000 --save-every 10000 --num-games 1024 --batch-size 1024 --buffer-size 40000000 --snapshot-interval 10000 --eps-decay-steps 10000000 --pool-size 4 --resume checkpoints\20260309104048\checkpoint_30000.pt
```

Run `python train_dql.py --help` for all available options.

```bash
# Launch the renderer with default settings
python mancala_renderer.py

# Launch with a specific random seed for the environments's random initialization
python mancala_renderer.py --seed 271828182

# Launch with a pre-loaded model checkpoint
python mancala_renderer.py --model checkpoints/20260309113705/checkpoint_50000.pt
```

## Future Experiments

- Train on games of 3+ players, non-standard board sizes, and higher stone counts per pit.
- Try residual networks for larger models on more complex game configurations.
- Evaluate trained models against simple baselines (random, greedy-capture) to measure absolute playing strength beyond pool win rate.
- Experiment with reward shaping scale (or remove it entirely) to compare convergence speed and final policy quality.
- Implement a model-vs-model wrapper to evaluate relative performance between any two checkpoints over many games.
- Run a round-robin tournament across all checkpoint snapshots to identify the strongest agent, and produce win frequency distributions per model to visualize strength progression over training.
- Implement MCTS for greatly improved action evaluation.
- Profile DNN inference vs. simulation stepping to identify the bottleneck:
  - If simulation-bound, add multiprocessing to `MancalaMultiEnv`, or use GPU kernels if necessary.
  - If inference-bound, scale up `num_games` to better utilize GPU batching.
