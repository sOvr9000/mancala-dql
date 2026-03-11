
import argparse
import copy
import os
import time
from collections import deque
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from mancala_env import MancalaMultiEnv


# ── Q-Network ────────────────────────────────────────────────────────

class QNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ── Replay Buffer ────────────────────────────────────────────────────

class ReplayBuffer:
    """Fixed-size replay buffer storing (s, a, r, s', done) tuples.

    Every transition is from the learner's perspective on both ends:
    s is the state when the learner moved, and s' is the state the next
    time it is the learner's turn (or a terminal state).
    """

    def __init__(self, capacity: int, state_dim: int, action_dim: int):
        self.capacity = capacity
        self.pos = 0
        self.size = 0
        self.states = np.empty((capacity, state_dim), dtype=np.float32)
        self.actions = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.next_states = np.empty((capacity, state_dim), dtype=np.float32)
        self.dones = np.empty(capacity, dtype=np.float32)
        self.next_valid_masks = np.ones((capacity, action_dim), dtype=bool)

    def push_batch(self, states, actions, rewards, next_states, dones, next_valid_masks):
        n = len(states)
        if n == 0:
            return
        idxs = np.arange(self.pos, self.pos + n) % self.capacity
        self.states[idxs] = states
        self.actions[idxs] = actions
        self.rewards[idxs] = rewards
        self.next_states[idxs] = next_states
        self.dones[idxs] = dones
        self.next_valid_masks[idxs] = next_valid_masks
        self.pos = (self.pos + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, batch_size: int, rng: np.random.Generator):
        idxs = rng.integers(0, self.size, size=batch_size)
        return (
            self.states[idxs],
            self.actions[idxs],
            self.rewards[idxs],
            self.next_states[idxs],
            self.dones[idxs],
            self.next_valid_masks[idxs],
        )


# ── Helpers ──────────────────────────────────────────────────────────

def flatten_state(state: np.ndarray) -> np.ndarray:
    """Flatten state from (N, players, slots, 6) to (N, players*slots*6)."""
    return state.reshape(state.shape[0], -1).astype(np.float32)


def select_actions_eps_greedy(
    q_net: QNetwork,
    states_flat: np.ndarray,
    valid_mask: np.ndarray,
    epsilon: float,
    device: torch.device,
    rng: np.random.Generator,
) -> np.ndarray:
    """Epsilon-greedy action selection with invalid-action masking."""
    n = len(states_flat)
    actions = np.empty(n, dtype=np.int64)

    explore = rng.random(n) < epsilon
    for i in np.where(explore)[0]:
        valid = np.where(valid_mask[i])[0]
        actions[i] = rng.choice(valid) if len(valid) > 0 else 0

    greedy_idx = np.where(~explore)[0]
    if len(greedy_idx) > 0:
        with torch.no_grad():
            s = torch.tensor(states_flat[greedy_idx], device=device)
            q = q_net(s).cpu().numpy()
        q[~valid_mask[greedy_idx]] = -np.inf
        actions[greedy_idx] = q.argmax(axis=1)

    return actions


def select_actions_greedy(
    q_net: QNetwork,
    states_flat: np.ndarray,
    valid_mask: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Pure greedy action selection (for opponent)."""
    with torch.no_grad():
        s = torch.tensor(states_flat, device=device)
        q = q_net(s).cpu().numpy()
    q[~valid_mask] = -np.inf
    return q.argmax(axis=1).astype(np.int64)


def select_actions(
    online_net: QNetwork,
    opponent_net: QNetwork,
    states_flat: np.ndarray,
    valid_mask: np.ndarray,
    learner_mask: np.ndarray,
    epsilon: float,
    device: torch.device,
    rng: np.random.Generator,
) -> np.ndarray:
    """Select actions for all games. Learner uses eps-greedy, opponent uses greedy."""
    n = len(states_flat)
    actions = np.empty(n, dtype=np.int64)

    learner_idx = np.where(learner_mask)[0]
    opponent_idx = np.where(~learner_mask)[0]

    if len(learner_idx) > 0:
        actions[learner_idx] = select_actions_eps_greedy(
            online_net, states_flat[learner_idx], valid_mask[learner_idx],
            epsilon, device, rng,
        )

    if len(opponent_idx) > 0:
        actions[opponent_idx] = select_actions_greedy(
            opponent_net, states_flat[opponent_idx], valid_mask[opponent_idx],
            device,
        )

    return actions


# ── Training ─────────────────────────────────────────────────────────

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    run_id = datetime.now().strftime("%Y%m%d%H%M%S")
    run_dir = os.path.join(args.save_dir, run_id)
    os.makedirs(run_dir, exist_ok=True)
    print(f"Run directory: {run_dir}")

    rng = np.random.default_rng(args.seed)
    env = MancalaMultiEnv(num_games=args.num_games, random_seed=args.seed)

    state_dim = env.num_players * env.slots_per_side * 6
    action_dim = env.slots_per_side - 1  # 6 pits

    online_net = QNetwork(state_dim, action_dim, args.hidden).to(device)
    target_net = QNetwork(state_dim, action_dim, args.hidden).to(device)
    target_net.load_state_dict(online_net.state_dict())

    # Opponent network and snapshot pool.
    opponent_net = QNetwork(state_dim, action_dim, args.hidden).to(device)
    opponent_net.load_state_dict(online_net.state_dict())
    opponent_pool: deque[dict] = deque(maxlen=args.pool_size)
    opponent_pool.append(copy.deepcopy(online_net.state_dict()))

    optimizer = optim.Adam(online_net.parameters(), lr=args.lr)
    buffer = ReplayBuffer(args.buffer_size, state_dim, action_dim)

    # Resume from checkpoint if requested.
    start_step = 0
    if args.resume:
        print(f"Loading checkpoint: {args.resume}")
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        online_net.load_state_dict(ckpt["online_state_dict"])
        if "target_state_dict" in ckpt:
            target_net.load_state_dict(ckpt["target_state_dict"])
        else:
            target_net.load_state_dict(ckpt["online_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        # Restore opponent pool or seed it with the loaded model.
        if "opponent_pool" in ckpt and ckpt["opponent_pool"]:
            for sd in ckpt["opponent_pool"]:
                opponent_pool.append(sd)
            # Clear the initial random snapshot we added.
            while len(opponent_pool) > args.pool_size:
                opponent_pool.popleft()
        else:
            opponent_pool.clear()
            opponent_pool.append(copy.deepcopy(online_net.state_dict()))
        # Load a random opponent from the pool.
        opponent_net.load_state_dict(opponent_pool[rng.integers(0, len(opponent_pool))])
        start_step = ckpt.get("step", 0)
        print(f"Resumed from step {start_step} | Pool has {len(opponent_pool)} snapshots")

    # The learner is always absolute player 0 in each game.
    LEARNER_PLAYER = 0
    num_players = env.num_players

    states = env.reset()
    states_flat = flatten_state(states)

    # Pending transitions per player per game. When a player moves, we
    # store (state, action, kalah_count). The transition completes the next
    # time that same player's turn comes around, or when the game terminates.
    # Shape: (num_players, num_games, ...).
    pending_states = np.zeros((num_players, env.num_games, state_dim), dtype=np.float32)
    pending_actions = np.zeros((num_players, env.num_games), dtype=np.int64)
    pending_kalah = np.zeros((num_players, env.num_games), dtype=np.float32)
    has_pending = np.zeros((num_players, env.num_games), dtype=bool)

    SHAPING_SCALE = 0.02

    total_transitions = 0
    ep_wins = deque(maxlen=5000)
    log_losses = deque(maxlen=200)
    t_start = time.perf_counter()

    print(f"Snapshot interval: {args.snapshot_interval} steps | Pool size: {args.pool_size}")

    end_step = start_step + args.total_steps
    for step in range(start_step + 1, end_step + 1):
        frac = min(1.0, total_transitions / args.eps_decay_steps)
        epsilon = args.eps_start + (args.eps_end - args.eps_start) * frac

        valid_mask = env.get_valid_action_masks()
        learner_mask = env.to_move == LEARNER_PLAYER

        actions = select_actions(
            online_net, opponent_net, states_flat, valid_mask,
            learner_mask, epsilon, device, rng,
        )

        # Record pending transitions for whichever player is moving.
        pre_to_move = env.to_move.copy()
        for p in range(num_players):
            moving = pre_to_move == p
            idx = np.where(moving)[0]
            if len(idx) > 0:
                pending_states[p, idx] = states_flat[idx]
                pending_actions[p, idx] = actions[idx]
                pending_kalah[p, idx] = env.boards[idx, p, -1].astype(np.float32)
                has_pending[p, idx] = True

        next_states, terminal, winners, _ = env.step(actions)
        next_states_flat = flatten_state(next_states)

        # Complete pending transitions for each player when either:
        # 1) The game terminated — reward is +1 win / -1 loss.
        # 2) It's that player's turn again — reward is 0 (ongoing).
        post_to_move = env.to_move
        for p in range(num_players):
            my_turn_again = post_to_move == p
            can_complete = has_pending[p] & (terminal | my_turn_again)
            complete_idx = np.where(can_complete)[0]

            if len(complete_idx) > 0:
                rewards = np.zeros(len(complete_idx), dtype=np.float32)
                dones = np.zeros(len(complete_idx), dtype=np.float32)

                # Shaping: reward proportional to stones captured since
                # this player's last turn. Only for non-terminal steps
                # (terminal games auto-reset, so kalah is already gone).
                non_term = ~terminal[complete_idx]
                next_valid = np.ones((len(complete_idx), action_dim), dtype=bool)
                if non_term.any():
                    nt_idx = complete_idx[non_term]
                    new_kalah = env.boards[nt_idx, p, -1].astype(np.float32)
                    rewards[non_term] = SHAPING_SCALE * (new_kalah - pending_kalah[p, nt_idx])
                    next_valid[non_term] = env.boards[nt_idx, p, :action_dim] > 0

                for j, i in enumerate(complete_idx):
                    if terminal[i]:
                        rewards[j] = 1.0 if winners[i] == p else -1.0
                        dones[j] = 1.0

                buffer.push_batch(
                    pending_states[p, complete_idx],
                    pending_actions[p, complete_idx],
                    rewards,
                    next_states_flat[complete_idx],
                    dones,
                    next_valid,
                )
                has_pending[p, complete_idx] = False
                total_transitions += len(complete_idx)

        # Games that terminated clear all pending state (the env auto-resets).
        has_pending[:, terminal] = False

        # Track wins for logging.
        for i in range(env.num_games):
            if terminal[i]:
                ep_wins.append(1.0 if winners[i] == LEARNER_PLAYER else 0.0)

        states_flat = next_states_flat

        # ── Learn ────────────────────────────────────────────────
        if buffer.size >= args.batch_size and step % args.train_every == 0:
            s, a, r, ns, d, ns_valid_np = buffer.sample(args.batch_size, rng)
            s_t = torch.tensor(s, device=device)
            a_t = torch.tensor(a, device=device).unsqueeze(1)
            r_t = torch.tensor(r, device=device)
            ns_t = torch.tensor(ns, device=device)
            d_t = torch.tensor(d, device=device)
            ns_valid = torch.tensor(ns_valid_np, device=device)

            q_values = online_net(s_t).gather(1, a_t).squeeze(1)

            # Double DQN target: online net picks the action, target net evaluates.
            # Use the stored next-state valid mask to prevent phantom Q-values on
            # empty pits from leaking into targets via the argmax.
            with torch.no_grad():
                next_q_online = online_net(ns_t)
                next_q_online[~ns_valid] = -float("inf")
                next_actions = next_q_online.argmax(dim=1, keepdim=True)
                next_q = target_net(ns_t).gather(1, next_actions).squeeze(1)
                target = r_t + args.gamma * next_q * (1.0 - d_t)

            loss = nn.functional.mse_loss(q_values, target)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(online_net.parameters(), args.grad_clip)
            optimizer.step()
            log_losses.append(loss.item())

        # ── Target sync ──────────────────────────────────────────
        if step % args.target_sync == 0:
            target_net.load_state_dict(online_net.state_dict())

        # ── Opponent snapshot ────────────────────────────────────
        if step % args.snapshot_interval == 0:
            opponent_pool.append(copy.deepcopy(online_net.state_dict()))
            # Sample a random past snapshot as the new opponent.
            chosen = rng.integers(0, len(opponent_pool))
            opponent_net.load_state_dict(opponent_pool[chosen])
            print(f"  -> opponent snapshot #{len(opponent_pool)} "
                  f"(playing vs pool[{chosen}])")

        # ── Logging ──────────────────────────────────────────────
        if step % args.log_every == 0:
            elapsed = time.perf_counter() - t_start
            mean_loss = np.mean(log_losses) if log_losses else 0.0
            p0_wr = np.mean(ep_wins) * 100 if ep_wins else 0.0
            print(
                f"step {step:>8d} | "
                f"trans {total_transitions:>10d} | "
                f"eps {epsilon:.3f} | "
                f"loss {mean_loss:.4f} | "
                f"p0 win% {p0_wr:.1f} | "
                f"buf {buffer.size:>8d} | "
                f"pool {len(opponent_pool):>2d} | "
                f"{elapsed:.1f}s"
            )

        # ── Checkpoint ───────────────────────────────────────────
        if args.save_every and step % args.save_every == 0:
            path = os.path.join(run_dir, f"checkpoint_{step}.pt")
            torch.save({
                "step": step,
                "online_state_dict": online_net.state_dict(),
                "target_state_dict": target_net.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "opponent_pool": list(opponent_pool),
            }, path)
            print(f"  -> saved {path}")

    # Final save.
    path = os.path.join(run_dir, "final.pt")
    torch.save({
        "step": end_step,
        "online_state_dict": online_net.state_dict(),
        "opponent_pool": list(opponent_pool),
    }, path)
    print(f"Training complete. Final model saved to {path}")


def parse_args():
    p = argparse.ArgumentParser(description="Train a Double-DQN agent for Mancala via self-play")
    p.add_argument("--num-games", type=int, default=512, help="parallel environments")
    p.add_argument("--total-steps", type=int, default=200_000, help="env step iterations (each steps all games)")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--buffer-size", type=int, default=500_000)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--eps-start", type=float, default=1.0)
    p.add_argument("--eps-end", type=float, default=0.05)
    p.add_argument("--eps-decay-steps", type=int, default=500_000, help="total transitions for linear eps decay")
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--target-sync", type=int, default=500, help="steps between target-net syncs")
    p.add_argument("--train-every", type=int, default=1, help="train every N steps")
    p.add_argument("--grad-clip", type=float, default=10.0)
    p.add_argument("--snapshot-interval", type=int, default=10_000, help="steps between opponent snapshots")
    p.add_argument("--pool-size", type=int, default=10, help="max opponent snapshots to keep")
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--save-every", type=int, default=10_000)
    p.add_argument("--save-dir", type=str, default="checkpoints")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", type=str, default=None, help="path to checkpoint .pt file to resume training from")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
