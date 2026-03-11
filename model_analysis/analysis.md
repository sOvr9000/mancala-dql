# Model Analysis

> **Disclaimer:** I am not an expert in Mancala strategy, but I understand some basic strategies. These appear to be learned by some model snapshots, and I provide my own interpretation of them.

## Overview

**Model:** `checkpoints/20260309113705/checkpoint_530000.pt`
- Trained via self-play for ~186 minutes across two sessions
- Generated and learned from 322,747,948 total state transitions
- Move evaluation is done entirely by the model (no MCTS)

**Goal:** Observe strategic move sequences produced directly by the model after a relatively short training session.

## Terminology

| Term | Definition |
|------|------------|
| Player 0 / Player 1 | Bottom / top player |
| Slot N | N-th slot from Player 0's bottom-left, or Player 1's top-right |
| Move N | Distributing stones from slot N (current player's perspective) |

The probability distributions (percentages in green) are obtained by applying softmax to the model's predicted Q-values.

## Game Trace — Seed 1618

Starting from `seed=1618`, I traced a single line of moves throughout the game. Player 0 plays the model's **highest-valued** moves; Player 1 plays the model's **lowest-valued** moves, to demonstrate basic strategy in multi-move sequences.

### Ply 1

![Ply 1](seed_1618/ply01.png)

The model values **move 2** for Player 0. This scores a point, prevents Player 1 from playing move 2 to capture the six stones in Player 0's slot 2, and creates an immediate threat of playing move 1 to capture Player 1's stones in slot 3.

---

### Ply 2

![Ply 2](seed_1618/ply02.png)

The model lowly values **move 5** for Player 1. The reason for its low Q-value is not immediately clear to me, though it may have a strategic basis that isn't obvious to an inexperienced player.

---

### Ply 3

![Ply 3](seed_1618/ply03.png)

The model values **moves 3, 4, and 5** for Player 0. These moves distribute stones into Player 1's slots 0–3, which moves 0–2 do not. Moves 4 and 5 rank higher than 3 because they free up a slot to potentially capture many of Player 1's stones.

**Note on move 4:** It immediately threatens a capture by setting slot 1 to three stones, which can then capture from Player 1's slot 1 and nearly forces Player 1 to play move 1. Simulating the resulting line shows that while Player 1 can capture many stones, it turns out to be a trap, as Player 0 recaptures even more stones later. Move 4 appears strong but carries risk.

I proceeded with **move 5** here and through the next three plies, reaching a notable position.

---

### Ply 7

![Ply 7](seed_1618/ply07.png)

The model very highly values **move 5** for Player 0. This begins an eight-move chain that produces the game's largest advantage, demonstrating that the model learned to sequence moves that earn free turns and conclude with a large capture.

---

### Ply 8

![Ply 8](seed_1618/ply08.png)

The model highly values **move 1** for Player 0. Moves 0 and 2 also win by immediately capturing 11 stones from Player 1, but the model correctly identifies the most rewarding line. Playing moves 1 → 5 → 2 → 5 → 4 → 5 leads to the position below.

---

### Ply 14

![Ply 14](seed_1618/ply14.png)

The model has exhausted all available free turns before executing the large capture. The resulting score is **22 to 3**, leaving Player 1 with no effective counterplay.
