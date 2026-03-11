"""
Pyglet renderer for a single game (index 0) of a MancalaMultiEnv instance.

Usage:
    python mancala_renderer.py

Controls:
    0-5: Play a pit (for the current player)
    R: Reset the game
    Click a highlighted pit to play it
    Click the toggle button to enable/disable animation
    ESC / close window: Quit
"""

import argparse
import math
import os
import threading
from datetime import datetime
from tkinter import Tk, filedialog

import numpy as np
import pyglet
import torch
from pyglet import gl, shapes, text, window

from mancala_commands import Sow, Capture, FullSweep, ActionEvent
from mancala_env import MancalaMultiEnv
from train_dql import QNetwork

# ── Colours ──────────────────────────────────────────────────────────────────
BG           = (30,  30,  35)
BOARD_FILL   = (62,  48,  30)
BOARD_EDGE   = (90,  70,  45)
PIT_FILL     = (45,  35,  22)
PIT_EDGE     = (100, 80,  50)
STORE_FILL   = (40,  32,  20)
STONE_COLOURS = [
    (190, 170, 140),
    (160, 145, 120),
    (210, 195, 165),
    (175, 155, 130),
    (200, 185, 155),
]
P0_COLOUR    = (100, 180, 255, 255)
P1_COLOUR    = (255, 130, 100, 255)
TEXT_DIM     = (160, 160, 155, 255)
TEXT_BRIGHT  = (240, 240, 230, 255)
HIGHLIGHT    = (255, 220,  80, 255)
BTN_FILL     = (55,  55,  60)
BTN_EDGE     = (120, 120, 115)
BTN_ON       = (80, 200, 120, 255)
BTN_OFF      = (200, 100, 80, 255)
PROB_COLOUR  = (50, 160, 80, 255)

# ── Layout ───────────────────────────────────────────────────────────────────
WIDTH, HEIGHT = 960, 480
BOARD_X, BOARD_Y, BOARD_W, BOARD_H = 40, 60, 880, 360
STORE_W      = 90
PIT_AREA_X   = BOARD_X + STORE_W + 20
PIT_AREA_W   = BOARD_W - 2 * (STORE_W + 20)
PIT_RADIUS   = 42
SEGMENTS     = 48

# ── Animation timing ────────────────────────────────────────────────────────
PICKUP_PAUSE    = 0.12
STONE_FLY_TIME  = 0.10
CAPTURE_FLY_TIME = 0.28
SWEEP_FLY_TIME   = 0.35
ARC_HEIGHT       = 25

# ── Buttons ────────────────────────────────────────────────────────────────
BTN_X, BTN_Y = WIDTH - 150, HEIGHT - 42
BTN_W, BTN_H = 140, 32
BTN2_X, BTN2_Y = BTN_X - BTN_W - 10, BTN_Y
BTN2_W, BTN2_H = BTN_W, BTN_H


def _ease(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def _stone_positions(cx: float, cy: float, count: int, radius: float):
    if count == 0:
        return []
    stone_r = max(3, min(8, int(14 - count * 0.4)))
    positions = []
    if count == 1:
        positions.append((cx, cy, stone_r))
    elif count <= 6:
        for i in range(count):
            angle = 2 * math.pi * i / count - math.pi / 2
            r = radius * 0.45
            positions.append((cx + r * math.cos(angle), cy + r * math.sin(angle), stone_r))
    elif count <= 12:
        inner = min(6, count)
        outer = count - inner
        for i in range(inner):
            angle = 2 * math.pi * i / inner - math.pi / 2
            r = radius * 0.28
            positions.append((cx + r * math.cos(angle), cy + r * math.sin(angle), stone_r))
        for i in range(outer):
            angle = 2 * math.pi * i / outer
            r = radius * 0.65
            positions.append((cx + r * math.cos(angle), cy + r * math.sin(angle), stone_r))
    else:
        for i in range(count):
            t = i / max(count - 1, 1)
            angle = t * 4 * math.pi
            r = t * radius * 0.7
            positions.append((cx + r * math.cos(angle), cy + r * math.sin(angle), stone_r))
    return positions


def _rounded_rect(batch, group, x, y, w, h, r, colour):
    result = []
    cr, cg, cb = colour[:3]
    ca = colour[3] if len(colour) > 3 else 255
    r = min(r, w // 2, h // 2)
    result.append(shapes.Rectangle(x + r, y, w - 2 * r, h, color=(cr, cg, cb, ca), batch=batch, group=group))
    result.append(shapes.Rectangle(x, y + r, w, h - 2 * r, color=(cr, cg, cb, ca), batch=batch, group=group))
    for cx, cy in [(x + r, y + r), (x + w - r, y + r), (x + r, y + h - r), (x + w - r, y + h - r)]:
        result.append(shapes.Circle(cx, cy, r, segments=SEGMENTS, color=(cr, cg, cb, ca), batch=batch, group=group))
    return result


def _circle_outline(batch, group, cx, cy, radius, colour, thickness=2):
    result = []
    cr, cg, cb = colour[:3]
    ca = colour[3] if len(colour) > 3 else 255
    n = SEGMENTS
    for i in range(n):
        a1 = 2 * math.pi * i / n
        a2 = 2 * math.pi * (i + 1) / n
        x1, y1 = cx + radius * math.cos(a1), cy + radius * math.sin(a1)
        x2, y2 = cx + radius * math.cos(a2), cy + radius * math.sin(a2)
        result.append(shapes.Line(x1, y1, x2, y2, thickness=thickness,
                                  color=(cr, cg, cb, ca), batch=batch, group=group))
    return result


def _rect_outline(batch, group, x, y, w, h, colour, thickness=2):
    cr, cg, cb = colour[:3]
    ca = colour[3] if len(colour) > 3 else 255
    c = (cr, cg, cb, ca)
    return [
        shapes.Line(x, y, x + w, y, thickness=thickness, color=c, batch=batch, group=group),
        shapes.Line(x + w, y, x + w, y + h, thickness=thickness, color=c, batch=batch, group=group),
        shapes.Line(x + w, y + h, x, y + h, thickness=thickness, color=c, batch=batch, group=group),
        shapes.Line(x, y + h, x, y, thickness=thickness, color=c, batch=batch, group=group),
    ]


class MancalaRenderer:
    """Renders game index 0 of a MancalaMultiEnv with pyglet, with optional animation."""

    def __init__(self, env: MancalaMultiEnv):
        self.env = env
        self.num_pits = env.slots_per_side - 1
        self.game_over = False
        self.winner = None
        self.final_board: np.ndarray | None = None
        self.history: list[tuple[np.ndarray, int]] = []

        # Model state
        self.model: QNetwork | None = None
        self.model_path: str | None = None

        # Animation state
        self.animate_enabled = True
        self.animating = False
        self.anim_board: np.ndarray | None = None
        self.anim_events: list[ActionEvent] = []
        self.anim_event_idx = 0
        self.anim_sub_idx = -1
        self.anim_timer = 0.0
        self.anim_progress = 0.0
        self.anim_action = 0

        self.window = pyglet.window.Window(WIDTH, HEIGHT, caption="Mancala", resizable=False)
        self.window.set_location(200, 200)

        self._compute_layout()

        self.window.on_draw = self._on_draw
        self.window.on_key_press = self._on_key_press
        self.window.on_mouse_press = self._on_mouse_press
        pyglet.clock.schedule_interval(self._update, 1.0 / 120)

    # ── Layout ───────────────────────────────────────────────────────────

    def _compute_layout(self):
        n = self.num_pits
        spacing = PIT_AREA_W / n
        y_top = BOARD_Y + BOARD_H * 0.70
        y_bot = BOARD_Y + BOARD_H * 0.30

        self.p0_pits = [(PIT_AREA_X + spacing * (i + 0.5), y_bot) for i in range(n)]
        self.p1_pits = [(PIT_AREA_X + spacing * (n - 1 - i + 0.5), y_top) for i in range(n)]

        mid_y = BOARD_Y + BOARD_H / 2
        self.p0_store = (BOARD_X + BOARD_W - STORE_W / 2, mid_y)
        self.p1_store = (BOARD_X + STORE_W / 2, mid_y)

    def _open_model_dialog(self):
        """Open a file dialog in a background thread to avoid blocking pyglet."""
        def _pick():
            root = Tk()
            root.withdraw()
            path = filedialog.askopenfilename(
                title="Load Model Checkpoint",
                filetypes=[("PyTorch checkpoint", "*.pt"), ("All files", "*.*")],
            )
            root.destroy()
            if path:
                pyglet.clock.schedule_once(lambda dt: self._load_model(path), 0)
        threading.Thread(target=_pick, daemon=True).start()

    def _load_model(self, path: str):
        """Load a QNetwork from a checkpoint file."""
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        state_dict = ckpt["online_state_dict"]
        # Infer dimensions from weight shapes.
        first_weight = state_dict["net.0.weight"]
        last_weight = state_dict["net.4.weight"]
        state_dim = first_weight.shape[1]
        hidden = first_weight.shape[0]
        action_dim = last_weight.shape[0]
        model = QNetwork(state_dim, action_dim, hidden)
        model.load_state_dict(state_dict)
        model.eval()
        self.model = model
        self.model_path = path

    def _get_model_probs(self, board: np.ndarray, to_move: int) -> np.ndarray | None:
        """Compute softmax probabilities over valid pits from the loaded model."""
        if self.model is None:
            return None
        flat = self.env._get_state()[0].reshape(1, -1).astype(np.float32)
        with torch.no_grad():
            q = self.model(torch.tensor(flat)).squeeze(0).numpy()
        # Mask invalid (empty) pits.
        valid = np.array([board[to_move, i] > 0 for i in range(self.num_pits)])
        if not valid.any():
            return None
        # Softmax over valid actions only.
        q_valid = np.where(valid, q[:self.num_pits], -np.inf)
        q_shifted = q_valid - q_valid[valid].max()
        exp_q = np.where(valid, np.exp(q_shifted), 0.0)
        probs = exp_q / exp_q.sum()
        return probs

    def _get_pos(self, row: int, slot: int) -> tuple[float, float]:
        """Screen position for a board cell."""
        if slot == self.env.kalah_slot_index:
            return self.p0_store if row == 0 else self.p1_store
        return (self.p0_pits if row == 0 else self.p1_pits)[slot]

    # ── Animation ─────────────────────────────────────────────────────────

    def _start_animation(self, action: int):
        board = self.env.boards[0]
        to_move = self.env.to_move[0]
        board_copy = board.copy()
        _, events = self.env._process_action(board_copy, to_move, action)
        self.anim_events = events
        self.anim_board = board.copy()
        self.anim_event_idx = 0
        self.anim_sub_idx = -1
        self.anim_timer = 0.0
        self.anim_progress = 0.0
        self.anim_action = action
        self.animating = True
        self._begin_current_event()

    def _begin_current_event(self):
        """Apply the start-of-event side effects on anim_board."""
        if self.anim_board is None:
            return
        ev = self.anim_events[self.anim_event_idx]
        match ev:
            case Sow() if self.anim_sub_idx == -1:
                s = ev.slot_from.slot
                self.anim_board[s.row, s.index] = 0
            case Capture():
                for swc in ev.slots_from:
                    self.anim_board[swc.slot.row, swc.slot.index] = 0
            case FullSweep():
                for rs in ev.sweeps:
                    for swc in rs.slots_from:
                        self.anim_board[swc.slot.row, swc.slot.index] = 0

    def _end_current_event(self):
        """Apply the end-of-event side effects on anim_board."""
        if self.anim_board is None:
            return
        ev = self.anim_events[self.anim_event_idx]
        match ev:
            case Sow() if self.anim_sub_idx >= 0:
                s = ev.slots[self.anim_sub_idx]
                self.anim_board[s.row, s.index] += 1
            case Capture():
                total = sum(swc.stone_count for swc in ev.slots_from)
                self.anim_board[ev.slot_to.row, ev.slot_to.index] += total
            case FullSweep():
                for rs in ev.sweeps:
                    total = sum(swc.stone_count for swc in rs.slots_from)
                    self.anim_board[rs.slot_to.row, rs.slot_to.index] += total

    def _finish_animation(self):
        self.animating = False
        final_snapshot = self.anim_board.copy() if self.anim_board is not None else None
        self.anim_board = None
        actions = np.zeros(self.env.num_games, dtype=int)
        actions[0] = self.anim_action
        _, terminal, winners, _ = self.env.step(actions)
        if terminal[0]:
            self.game_over = True
            self.winner = int(winners[0])
            self.final_board = final_snapshot

    def _update(self, dt: float):
        if not self.animating:
            return

        self.anim_timer += dt
        ev = self.anim_events[self.anim_event_idx]
        match ev:
            case Sow():
                duration = PICKUP_PAUSE if self.anim_sub_idx == -1 else STONE_FLY_TIME
            case Capture():
                duration = CAPTURE_FLY_TIME
            case FullSweep():
                duration = SWEEP_FLY_TIME
        self.anim_progress = min(1.0, self.anim_timer / duration)

        if self.anim_timer >= duration:
            self._end_current_event()
            # Advance within Sow sub-steps or to the next event.
            advanced = False
            if isinstance(ev, Sow) and self.anim_sub_idx < len(ev.slots) - 1:
                self.anim_sub_idx += 1
                advanced = True
            if not advanced:
                self.anim_event_idx += 1
                self.anim_sub_idx = -1
            self.anim_timer = 0.0
            self.anim_progress = 0.0
            if self.anim_event_idx >= len(self.anim_events):
                self._finish_animation()
            else:
                self._begin_current_event()

    # ── Drawing ──────────────────────────────────────────────────────────

    def _on_draw(self):
        self.window.clear()
        gl.glClearColor(BG[0] / 255, BG[1] / 255, BG[2] / 255, 1.0)
        self.window.clear()

        batch = pyglet.graphics.Batch()
        bg_grp    = pyglet.graphics.Group(order=0)
        pit_grp   = pyglet.graphics.Group(order=1)
        stone_grp = pyglet.graphics.Group(order=2)
        text_grp  = pyglet.graphics.Group(order=3)
        fly_grp   = pyglet.graphics.Group(order=4)
        over_grp  = pyglet.graphics.Group(order=5)
        keep = []

        if self.anim_board is not None:
            board = self.anim_board
        elif self.game_over and self.final_board is not None:
            board = self.final_board
        else:
            board = self.env.boards[0]
        to_move = self.env.to_move[0]

        # ── Board background ─────────────────────────────────────────────
        keep += _rounded_rect(batch, bg_grp, BOARD_X, BOARD_Y, BOARD_W, BOARD_H, 24, BOARD_FILL)

        # ── Stores ───────────────────────────────────────────────────────
        for player, (sx, sy) in enumerate([self.p0_store, self.p1_store]):
            stones = int(board[player, self.env.kalah_slot_index])
            store_h = BOARD_H - 60
            store_w = STORE_W - 20
            rx, ry = sx - store_w / 2, sy - store_h / 2
            keep += _rounded_rect(batch, pit_grp, rx, ry, store_w, store_h, 32, STORE_FILL)

            rng = np.random.default_rng(seed=player * 1000 + stones)
            for stx, sty, sr in _stone_positions(sx, sy, stones, min(store_w, store_h) / 2 - 6):
                col = STONE_COLOURS[rng.integers(len(STONE_COLOURS))]
                keep.append(shapes.Circle(stx, sty, sr, segments=12, color=(*col, 255), batch=batch, group=stone_grp))
                keep.append(shapes.Circle(stx - sr / 3, sty + sr / 3, max(1, sr // 3), segments=8,
                                          color=(255, 255, 255, 120), batch=batch, group=stone_grp))

            keep.append(text.Label(str(stones), font_name="Segoe UI", font_size=16,
                                   x=sx, y=ry - 6, anchor_x="center", anchor_y="top",
                                   color=TEXT_BRIGHT, batch=batch, group=text_grp))

        # ── Pits ─────────────────────────────────────────────────────────
        input_ok = not self.animating and not self.game_over
        for player, pits in enumerate([self.p0_pits, self.p1_pits]):
            for i, (px, py) in enumerate(pits):
                stones = int(board[player, i])
                is_playable = input_ok and player == to_move and stones > 0

                keep.append(shapes.Circle(px, py, PIT_RADIUS, segments=SEGMENTS,
                                          color=(*PIT_FILL, 255), batch=batch, group=pit_grp))
                if is_playable:
                    keep += _circle_outline(batch, pit_grp, px, py, PIT_RADIUS, HIGHLIGHT, 3)

                rng = np.random.default_rng(seed=player * 100 + i * 10 + stones)
                for stx, sty, sr in _stone_positions(px, py, stones, PIT_RADIUS - 4):
                    col = STONE_COLOURS[rng.integers(len(STONE_COLOURS))]
                    keep.append(shapes.Circle(stx, sty, sr, segments=12, color=(*col, 255), batch=batch, group=stone_grp))
                    keep.append(shapes.Circle(stx - sr / 3, sty + sr / 3, max(1, sr // 3), segments=8,
                                              color=(255, 255, 255, 120), batch=batch, group=stone_grp))

                count_col = TEXT_BRIGHT if is_playable else TEXT_DIM
                label_y = py - PIT_RADIUS - 6 if player == 0 else py + PIT_RADIUS + 6
                anchor_y = "top" if player == 0 else "bottom"
                keep.append(text.Label(str(stones), font_name="Segoe UI", font_size=11,
                                       x=px, y=label_y, anchor_x="center", anchor_y=anchor_y,
                                       color=count_col, batch=batch, group=text_grp))

                if is_playable:
                    hint_y = py + PIT_RADIUS + 6 if player == 0 else py - PIT_RADIUS - 6
                    hint_anchor = "bottom" if player == 0 else "top"
                    keep.append(text.Label(str(i), font_name="Segoe UI", font_size=12,
                                           x=px, y=hint_y, anchor_x="center", anchor_y=hint_anchor,
                                           color=HIGHLIGHT, batch=batch, group=text_grp))

        # ── Model probabilities ────────────────────────────────────────────
        if self.model is not None and not self.animating and not self.game_over:
            probs = self._get_model_probs(board, int(to_move))
            if probs is not None:
                pits = self.p0_pits if to_move == 0 else self.p1_pits
                for i, (px, py) in enumerate(pits):
                    if board[to_move, i] == 0:
                        continue
                    pct = probs[i] * 100
                    # Stack below stone count (player 0) or above it (player 1).
                    if to_move == 0:
                        prob_y = py - PIT_RADIUS - 22
                        prob_anchor = "top"
                    else:
                        prob_y = py + PIT_RADIUS + 22
                        prob_anchor = "bottom"
                    keep.append(text.Label(f"{pct:.0f}%", font_name="Segoe UI", font_size=10,
                                           x=px, y=prob_y, anchor_x="center", anchor_y=prob_anchor,
                                           color=PROB_COLOUR, batch=batch, group=fly_grp))

        # ── Flying stones (animation) ────────────────────────────────────
        if self.animating and self.anim_event_idx < len(self.anim_events):
            ev = self.anim_events[self.anim_event_idx]
            t = _ease(self.anim_progress)

            match ev:
                case Sow() if self.anim_sub_idx >= 0:
                    idx = self.anim_sub_idx
                    if idx == 0:
                        src = ev.slot_from.slot
                    else:
                        src = ev.slots[idx - 1]
                    dst = ev.slots[idx]
                    fx, fy = self._get_pos(src.row, src.index)
                    tx, ty = self._get_pos(dst.row, dst.index)
                    sx = fx + (tx - fx) * t
                    sy = fy + (ty - fy) * t + ARC_HEIGHT * math.sin(math.pi * t)
                    sr = 7
                    keep.append(shapes.Circle(sx, sy, sr + 2, segments=12,
                                              color=(0, 0, 0, 80), batch=batch, group=fly_grp))
                    keep.append(shapes.Circle(sx, sy, sr, segments=12,
                                              color=(220, 200, 170, 255), batch=batch, group=fly_grp))
                    keep.append(shapes.Circle(sx - 2, sy + 2, 3, segments=8,
                                              color=(255, 255, 255, 160), batch=batch, group=fly_grp))

                case Capture():
                    dx, dy = self._get_pos(ev.slot_to.row, ev.slot_to.index)
                    for swc in ev.slots_from:
                        fx, fy = self._get_pos(swc.slot.row, swc.slot.index)
                        count = swc.stone_count
                        rng = np.random.default_rng(seed=swc.slot.row * 100 + swc.slot.index * 10 + count)
                        for j in range(count):
                            offset_x = rng.integers(-8, 9)
                            offset_y = rng.integers(-8, 9)
                            sx = fx + (dx - fx) * t + offset_x * (1 - t)
                            sy = fy + (dy - fy) * t + offset_y * (1 - t) + ARC_HEIGHT * 1.2 * math.sin(math.pi * t)
                            sr = 6
                            col = STONE_COLOURS[rng.integers(len(STONE_COLOURS))]
                            keep.append(shapes.Circle(sx, sy, sr + 1, segments=12,
                                                      color=(0, 0, 0, 60), batch=batch, group=fly_grp))
                            keep.append(shapes.Circle(sx, sy, sr, segments=12,
                                                      color=(*col, 255), batch=batch, group=fly_grp))

                case FullSweep():
                    for rs in ev.sweeps:
                        dx, dy = self._get_pos(rs.slot_to.row, rs.slot_to.index)
                        for swc in rs.slots_from:
                            fx, fy = self._get_pos(swc.slot.row, swc.slot.index)
                            count = swc.stone_count
                            rng = np.random.default_rng(seed=swc.slot.row * 100 + swc.slot.index * 10 + count)
                            for j in range(count):
                                offset_x = rng.integers(-8, 9)
                                offset_y = rng.integers(-8, 9)
                                sx = fx + (dx - fx) * t + offset_x * (1 - t)
                                sy = fy + (dy - fy) * t + offset_y * (1 - t) + ARC_HEIGHT * 1.5 * math.sin(math.pi * t)
                                sr = 6
                                col = STONE_COLOURS[rng.integers(len(STONE_COLOURS))]
                                keep.append(shapes.Circle(sx, sy, sr + 1, segments=12,
                                                          color=(0, 0, 0, 60), batch=batch, group=fly_grp))
                                keep.append(shapes.Circle(sx, sy, sr, segments=12,
                                                          color=(*col, 255), batch=batch, group=fly_grp))

        # ── Player labels ────────────────────────────────────────────────
        keep.append(text.Label("Player 0", font_name="Segoe UI", font_size=16,
                               x=BOARD_X + BOARD_W - STORE_W // 2, y=BOARD_Y - 12,
                               anchor_x="center", anchor_y="top",
                               color=P0_COLOUR, batch=batch, group=text_grp))
        keep.append(text.Label("Player 1", font_name="Segoe UI", font_size=16,
                               x=BOARD_X + STORE_W // 2, y=BOARD_Y + BOARD_H + 12,
                               anchor_x="center", anchor_y="bottom",
                               color=P1_COLOUR, batch=batch, group=text_grp))

        # ── Turn / status ────────────────────────────────────────────────
        if not self.game_over:
            turn_col = P0_COLOUR if to_move == 0 else P1_COLOUR
            status = f"Player {to_move}'s turn"
            if self.animating:
                status += "  (animating...)"
            keep.append(text.Label(status, font_name="Segoe UI", font_size=26,
                                   x=WIDTH // 2, y=HEIGHT - 20,
                                   anchor_x="center", anchor_y="top",
                                   color=turn_col, batch=batch, group=text_grp))
        else:
            win_col = P0_COLOUR if self.winner == 0 else P1_COLOUR
            keep.append(text.Label(f"Player {self.winner} wins!  Press R to play again",
                                   font_name="Segoe UI", font_size=14,
                                   x=WIDTH // 2, y=10,
                                   anchor_x="center", anchor_y="bottom",
                                   color=win_col, batch=batch, group=text_grp))

        # ── Animation toggle button ──────────────────────────────────────
        keep += _rounded_rect(batch, text_grp, BTN_X, BTN_Y, BTN_W, BTN_H, 8, BTN_FILL)
        keep += _rect_outline(batch, text_grp, BTN_X, BTN_Y, BTN_W, BTN_H, BTN_EDGE, 1)
        on = self.animate_enabled
        lbl = "Anim: ON" if on else "Anim: OFF"
        lbl_col = BTN_ON if on else BTN_OFF
        keep.append(text.Label(lbl, font_name="Segoe UI", font_size=13,
                               x=BTN_X + BTN_W // 2, y=BTN_Y + BTN_H // 2,
                               anchor_x="center", anchor_y="center",
                               color=lbl_col, batch=batch, group=fly_grp))

        # ── Load Model button ─────────────────────────────────────────────
        keep += _rounded_rect(batch, text_grp, BTN2_X, BTN2_Y, BTN2_W, BTN2_H, 8, BTN_FILL)
        keep += _rect_outline(batch, text_grp, BTN2_X, BTN2_Y, BTN2_W, BTN2_H, BTN_EDGE, 1)
        model_lbl = "Model: ON" if self.model is not None else "Load Model"
        model_col = BTN_ON if self.model is not None else TEXT_DIM
        keep.append(text.Label(model_lbl, font_name="Segoe UI", font_size=13,
                               x=BTN2_X + BTN2_W // 2, y=BTN2_Y + BTN2_H // 2,
                               anchor_x="center", anchor_y="center",
                               color=model_col, batch=batch, group=fly_grp))

        batch.draw()

    # ── Input ────────────────────────────────────────────────────────────

    def _handle_action(self, pit: int):
        if self.game_over or self.animating:
            return
        board = self.env.boards[0]
        to_move = self.env.to_move[0]
        if pit < 0 or pit >= self.num_pits:
            return
        if board[to_move, pit] == 0:
            return

        self.history.append((board.copy(), int(to_move)))

        if self.animate_enabled:
            self._start_animation(pit)
        else:
            snapshot = board.copy()
            self.env._process_action(snapshot, to_move, pit)
            actions = np.zeros(self.env.num_games, dtype=int)
            actions[0] = pit
            _, terminal, winners, _ = self.env.step(actions)
            if terminal[0]:
                self.game_over = True
                self.winner = int(winners[0])
                self.final_board = snapshot

    def _on_key_press(self, symbol, modifiers):
        if symbol == window.key.ESCAPE:
            self.window.close()
            return
        if symbol == window.key.R:
            self.animating = False
            self.anim_board = None
            self.env.reset()
            self.game_over = False
            self.winner = None
            self.final_board = None
            self.history.clear()
            return
        if symbol == window.key.U:
            if self.animating or not self.history:
                return
            board_snap, to_move_snap = self.history.pop()
            self.env.boards[0] = board_snap
            self.env.to_move[0] = to_move_snap
            self.game_over = False
            self.winner = None
            self.final_board = None
            return
        key_map = {
            window.key._0: 0, window.key.NUM_0: 0,
            window.key._1: 1, window.key.NUM_1: 1,
            window.key._2: 2, window.key.NUM_2: 2,
            window.key._3: 3, window.key.NUM_3: 3,
            window.key._4: 4, window.key.NUM_4: 4,
            window.key._5: 5, window.key.NUM_5: 5,
        }
        if symbol == window.key.V:
            os.makedirs("screenshots", exist_ok=True)
            filename = f"screenshots/{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            pyglet.image.get_buffer_manager().get_color_buffer().save(filename)
            print(f"Screenshot saved: {filename}")
            return
        if symbol in key_map:
            self._handle_action(key_map[symbol])

    def _on_mouse_press(self, x, y, button, modifiers):
        if button != pyglet.window.mouse.LEFT:  # type: ignore
            return

        # Check toggle button
        if BTN_X <= x <= BTN_X + BTN_W and BTN_Y <= y <= BTN_Y + BTN_H:
            self.animate_enabled = not self.animate_enabled
            return

        # Check Load Model button
        if BTN2_X <= x <= BTN2_X + BTN2_W and BTN2_Y <= y <= BTN2_Y + BTN2_H:
            if self.model is not None:
                self.model = None
                self.model_path = None
            else:
                self._open_model_dialog()
            return

        if self.animating:
            return

        to_move = self.env.to_move[0]
        pits = self.p0_pits if to_move == 0 else self.p1_pits
        for i, (px, py) in enumerate(pits):
            if math.hypot(x - px, y - py) <= PIT_RADIUS:
                self._handle_action(i)
                return

    def run(self):
        pyglet.app.run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Mancala renderer")
    parser.add_argument("--seed", type=int, default=1618, help="Random seed")
    parser.add_argument("--model", type=str, default=None, help="Path to a model checkpoint to load on launch")
    args = parser.parse_args()

    env = MancalaMultiEnv(
        num_games=1,
        slots_per_side=7,
        num_players=2,
        random_seed=args.seed,
        produce_events=True,
    )
    env.reset()
    renderer = MancalaRenderer(env)
    if args.model:
        renderer._load_model(args.model)
    renderer.run()
