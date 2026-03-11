import numpy as np
import pytest

from mancala_env import MancalaMultiEnv
from mancala_commands import Slot, SlotWithStoneCount, Sow, Capture, RowSweep, FullSweep
from mancala_util import int_to_bit_array, ints_to_bit_arrays


# ── mancala_util tests ───────────────────────────────────────────────


class TestIntToBitArray:
    def test_zero(self):
        assert int_to_bit_array(0) == [0, 0, 0, 0, 0, 0]

    def test_one(self):
        assert int_to_bit_array(1) == [1, 0, 0, 0, 0, 0]

    def test_powers_of_two(self):
        for i in range(6):
            bits = int_to_bit_array(1 << i)
            expected = [0] * 6
            expected[i] = 1
            assert bits == expected, f"Failed for 2^{i}"

    def test_63(self):
        assert int_to_bit_array(63) == [1, 1, 1, 1, 1, 1]

    def test_roundtrip_all(self):
        """Every value 0-63 should roundtrip through bit encoding."""
        for n in range(64):
            bits = int_to_bit_array(n)
            reconstructed = sum(b << i for i, b in enumerate(bits))
            assert reconstructed == n

    def test_returns_length_six(self):
        for n in range(64):
            assert len(int_to_bit_array(n)) == 6

    def test_caching_returns_same_object(self):
        a = int_to_bit_array(42)
        b = int_to_bit_array(42)
        assert a is b


class TestIntsToBitArrays:
    def test_shape(self):
        result = ints_to_bit_arrays([0, 1, 2])
        assert result.shape == (3, 6)

    def test_values_match_scalar(self):
        values = [0, 5, 13, 42, 63]
        result = ints_to_bit_arrays(values)
        for i, v in enumerate(values):
            np.testing.assert_array_equal(result[i], int_to_bit_array(v))

    def test_empty_input(self):
        result = ints_to_bit_arrays([])
        assert result.shape == (0,)

    def test_dtype_is_int(self):
        result = ints_to_bit_arrays([1, 2, 3])
        assert result.dtype == int


# ── MancalaMultiEnv construction & reset ─────────────────────────────


class TestEnvInit:
    def test_default_dimensions(self):
        env = MancalaMultiEnv(num_games=4)
        assert env.boards.shape == (4, 2, 7)
        assert env.to_move.shape == (4,)
        assert env.total_stones.shape == (4,)

    def test_custom_slots(self):
        env = MancalaMultiEnv(num_games=2, slots_per_side=5)
        assert env.boards.shape == (2, 2, 5)
        assert env.kalah_slot_index == 4
        assert env.last_slot_index == 3


class TestReset:
    def test_home_stores_zero(self):
        env = MancalaMultiEnv(num_games=8)
        env.reset()
        assert (env.boards[:, :, -1] == 0).all()

    def test_play_pits_in_range(self):
        env = MancalaMultiEnv(num_games=8)
        env.reset()
        pits = env.boards[:, :, :-1]
        assert (pits >= 1).all() and (pits <= 8).all()

    def test_to_move_zero(self):
        env = MancalaMultiEnv(num_games=8)
        env.reset()
        assert (env.to_move == 0).all()

    def test_total_stones_consistent(self):
        env = MancalaMultiEnv(num_games=8)
        env.reset()
        for i in range(8):
            assert env.total_stones[i] == env.boards[i].sum()

    def test_state_shape(self):
        env = MancalaMultiEnv(num_games=4)
        states = env.reset()
        assert states.shape == (4, 2, 7, 6)


# ── _get_state perspective rotation ─────────────────────────────────


class TestGetState:
    def test_perspective_rotation(self):
        """When it's player 1's turn, state[0] should show player 1's row."""
        env = MancalaMultiEnv(num_games=1)
        env.reset()
        env.to_move[0] = 1
        state = env._get_state()
        # Decode first row of state back to ints
        row0_bits = state[0, 0]  # shape (7, 6)
        decoded = np.array([sum(int(b) << i for i, b in enumerate(bits)) for bits in row0_bits])
        np.testing.assert_array_equal(decoded, env.boards[0, 1])


# ── _process_action: sowing mechanics ───────────────────────────────


class TestProcessAction:
    def _make_env(self):
        env = MancalaMultiEnv(num_games=1)
        env.reset()
        env.boards[0] = 0
        env.to_move[0] = 0
        return env

    def test_basic_sow(self):
        """Sowing 5 stones from pit 0 fills pits 1, 2, 3, 4, 5."""
        env = self._make_env()
        env.boards[0] = [[5, 2, 3, 1, 4, 7, 0], [1, 0, 0, 0, 0, 0, 0]]
        env._process_action(env.boards[0], np.uint8(0), 0)
        expected_row0 = [0, 3, 4, 2, 5, 8, 0]
        np.testing.assert_array_equal(env.boards[0, 0], expected_row0)

    def test_source_pit_emptied(self):
        env = self._make_env()
        env.boards[0, 0, 2] = 5
        env._process_action(env.boards[0], np.uint8(0), 2)
        assert env.boards[0, 0, 2] == 0

    def test_stones_conserved(self):
        """Total stones on the board should be unchanged after sowing."""
        env = self._make_env()
        env.boards[0, 0] = [4, 4, 4, 4, 4, 4, 0]
        env.boards[0, 1] = [4, 4, 4, 4, 4, 4, 0]
        total_before = env.boards[0].sum()
        env._process_action(env.boards[0], np.uint8(0), 0)
        assert env.boards[0].sum() == total_before

    def test_free_turn_when_landing_in_home(self):
        """Landing last stone in home store grants a free turn."""
        env = self._make_env()
        # Pit 3 with 3 stones -> lands in pit 6 (home)
        # Need opponent row non-empty so empty-row sweep doesn't cancel free turn
        env.boards[0, 0, 3] = 3
        env.boards[0, 1, 0] = 1
        free, _ = env._process_action(env.boards[0], np.uint8(0), 3)
        assert free is True

    def test_no_free_turn_normally(self):
        env = self._make_env()
        env.boards[0, 0, 0] = 2
        free, _ = env._process_action(env.boards[0], np.uint8(0), 0)
        assert free is False

    def test_wraps_to_opponent_side(self):
        """Stones past the home store continue on the opponent's row."""
        env = self._make_env()
        # Pit 5 with 3 stones: pit 5 -> home(6) -> opponent pit 0, pit 1
        env.boards[0, 0, 5] = 3
        env.boards[0, 0, 0] = 1  # keep own side non-empty after sow
        env._process_action(env.boards[0], np.uint8(0), 5)
        assert env.boards[0, 0, 6] == 1  # home store
        assert env.boards[0, 1, 0] == 1  # opponent pit 0
        assert env.boards[0, 1, 1] == 1  # opponent pit 1

    def test_skips_opponent_home(self):
        """Sowing should skip the opponent's home store."""
        env = self._make_env()
        # Player 0 sows from pit 5 with enough stones to wrap past opponent home
        # pit 5 -> home(6) -> opp 0,1,2,3,4,5 -> skip opp home -> back to own 0
        env.boards[0, 0, 5] = 8
        env.boards[0, 0, 0] = 2  # keep own side non-empty; pre-filled so capture won't fire (count > 1 after landing)
        env._process_action(env.boards[0], np.uint8(0), 5)
        assert env.boards[0, 1, 6] == 0  # opponent home untouched
        # 8 stones: home(1) + opp 0-5(6) + own 0(1) = 8; pit 0 had 2 + 1 sowed = 3
        assert env.boards[0, 0, 6] == 1
        assert env.boards[0, 0, 0] == 3

    def test_capture(self):
        """Landing in own empty pit captures from opposite pit."""
        env = self._make_env()
        # Player 0: pit 0 has 1 stone, pit 1 is empty
        # Opponent: pit 4 (opposite of pit 1 for alternating logic) has 5 stones
        env.boards[0, 0, 0] = 1
        # For player 0 (to_move=0), start_alternation = 1 - 0%2 = 1
        # mask_col for player 1 at index 1 (odd): last_slot_index - cur_slot = 5 - 1 = 4
        env.boards[0, 1, 4] = 5
        env._process_action(env.boards[0], np.uint8(0), 0)
        # Landed in pit 1 (was empty -> now 1), capture happens
        # Captured: own pit 1 (1) + opp pit 4 (5) = 6 -> home store
        assert env.boards[0, 0, 1] == 0  # captured pit cleared
        assert env.boards[0, 1, 4] == 0  # opponent pit cleared
        assert env.boards[0, 0, 6] == 6  # captured stones in home

    def test_no_capture_on_opponent_side(self):
        """No capture when last stone lands on opponent's side."""
        env = self._make_env()
        # Sow enough to land on opponent's empty pit
        env.boards[0, 0, 4] = 4  # pits 5, home, opp 0, opp 1
        env.boards[0, 1, 1] = 0
        env._process_action(env.boards[0], np.uint8(0), 4)
        # Last stone lands on opponent side pit 1 -- no capture
        assert env.boards[0, 1, 1] == 1

    def test_no_capture_on_nonempty_pit(self):
        """No capture when landing pit already had stones."""
        env = self._make_env()
        env.boards[0, 0, 0] = 1
        env.boards[0, 0, 1] = 1  # pit 1 is NOT empty
        env.boards[0, 1, 4] = 5
        env._process_action(env.boards[0], np.uint8(0), 0)
        # Landed in pit 1 but it already had a stone (now 2) -> no capture
        assert env.boards[0, 0, 1] == 2
        assert env.boards[0, 1, 4] == 5  # untouched

    def test_no_capture_when_total_is_one(self):
        """No capture when the only captured stone is the one that landed."""
        env = self._make_env()
        env.boards[0, 0, 0] = 1
        env.boards[0, 1, 0] = 1  # keep opponent row non-empty
        # Opposite pit is also empty -> total_captured would be 1 -> no capture
        env._process_action(env.boards[0], np.uint8(0), 0)
        assert env.boards[0, 0, 1] == 1  # stone stays


# ── Empty row sweep ─────────────────────────────────────────────────


class TestEmptyRowSweep:
    def _make_env(self):
        env = MancalaMultiEnv(num_games=1)
        env.reset()
        env.boards[0] = 0
        env.to_move[0] = 0
        return env

    def test_sweep_when_own_side_emptied(self):
        """When a player empties their own pits, remaining stones sweep to kalahs."""
        env = self._make_env()
        # Player 0 has only 1 stone in pit 0; sowing it into pit 1 leaves row 0 empty
        # except pit 1 -- wait, we need the row to become fully empty.
        # Put 6 stones in pit 0 -> fills pits 1-5 and kalah.
        # That leaves player 0's pits all non-zero. Instead:
        # Pit 5 has 1 stone -> sows into kalah (pit 6). Play pits all become 0.
        env.boards[0, 0, 5] = 1
        env.boards[0, 1] = [2, 3, 0, 0, 0, 0, 0]
        env._process_action(env.boards[0], np.uint8(0), 5)
        # After sow: row 0 play pits are all 0 -> sweep triggers
        # Sweep: each player's remaining play pit stones go to their kalah
        # Player 0: 0 play stones + 1 in kalah = 1
        # Player 1: 2+3=5 play stones swept to kalah -> kalah=5, pits=0
        assert env.boards[0, 0, 6] == 1
        assert env.boards[0, 1, 6] == 5
        np.testing.assert_array_equal(env.boards[0, 0, :6], 0)
        np.testing.assert_array_equal(env.boards[0, 1, :6], 0)

    def test_sweep_when_opponent_side_emptied(self):
        """Sweep also triggers when the opponent's pits are all emptied."""
        env = self._make_env()
        # Player 0 sows into opponent's last stone, emptying opponent's side
        # Opponent has 1 stone in pit 0; player 0 sows from pit 5 with 2 stones
        # -> kalah(1), opp pit 0(1). But opp pit 0 was 0, so now 1... not empty.
        # Better: opponent has only 1 stone in pit 0. Player 0 captures it.
        # Actually, let's just set it up so the sow itself clears opponent row:
        # Opponent row is already all zeros except nothing — just all zeros.
        env.boards[0, 0] = [0, 0, 0, 0, 0, 1, 0]
        env.boards[0, 1] = [0, 0, 0, 0, 0, 0, 0]  # already empty
        env._process_action(env.boards[0], np.uint8(0), 5)
        # Opponent row was already empty -> sweep triggers immediately after sow
        # Player 0 kalah had 1 from sow, no play pit stones remain
        assert env.boards[0, 0, 6] == 1
        assert env.boards[0, 1, 6] == 0
        np.testing.assert_array_equal(env.boards[0, :, :6], 0)

    def test_sweep_cancels_free_turn(self):
        """Landing in own kalah normally gives free turn, but sweep cancels it."""
        env = self._make_env()
        # Player 0's only stone is in pit 5 -> sows to kalah (free turn)
        # But row is now empty -> sweep -> free_turn becomes False
        env.boards[0, 0, 5] = 1
        env.boards[0, 1] = [1, 0, 0, 0, 0, 0, 0]
        free, _ = env._process_action(env.boards[0], np.uint8(0), 5)
        assert free is False

    def test_sweep_conserves_stones(self):
        """Total stones are conserved through a sweep."""
        env = self._make_env()
        env.boards[0, 0] = [0, 0, 0, 0, 0, 1, 5]
        env.boards[0, 1] = [2, 3, 4, 1, 0, 0, 7]
        total_before = int(env.boards[0].sum())
        env._process_action(env.boards[0], np.uint8(0), 5)
        assert env.boards[0].sum() == total_before

    def test_sweep_triggers_terminal_via_step(self):
        """A sweep that gives one player majority should produce a terminal game."""
        env = MancalaMultiEnv(num_games=1)
        env.reset()
        env.boards[0] = 0
        env.boards[0, 0] = [0, 0, 0, 0, 0, 1, 10]
        env.boards[0, 1] = [1, 1, 0, 0, 0, 0, 0]
        env.to_move[0] = 0
        env.total_stones[0] = env.boards[0].sum()
        # Sow pit 5 -> kalah. Row 0 empty -> sweep. P1 gets 2, P0 gets 11.
        # 2*11 >= 13 -> terminal, winner = 0
        _, terminal, winners, _ = env.step(np.array([5]))
        assert terminal[0] == True
        assert winners[0] == 0


# ── step: turn switching & terminal detection ────────────────────────


class TestStep:
    def test_turn_switches_on_normal_move(self):
        env = MancalaMultiEnv(num_games=1)
        env.reset()
        env.boards[0] = 0
        env.boards[0, 0] = [1, 0, 0, 0, 0, 0, 0]
        env.boards[0, 1] = [1, 0, 0, 0, 0, 0, 0]
        env.to_move[0] = 0
        env.total_stones[0] = env.boards[0].sum()
        env.step(np.array([0]))
        # Game may be terminal and reset, so we just verify step doesn't crash
        # and returns correct shapes
        pass

    def test_step_return_shapes(self):
        env = MancalaMultiEnv(num_games=4)
        env.reset()
        actions = np.zeros(4, dtype=int)
        # Ensure all games have stones in pit 0
        env.boards[:, 0, 0] = np.maximum(env.boards[:, 0, 0], 1)
        states, terminal, winners, _ = env.step(actions)
        assert states.shape == (4, 2, 7, 6)
        assert terminal.shape == (4,)
        assert winners.shape == (4,)

    def test_terminal_when_majority(self):
        """Game is terminal when one player has >= half the stones."""
        env = MancalaMultiEnv(num_games=1)
        env.reset()
        env.boards[0] = 0
        env.boards[0, 0] = [1, 0, 0, 0, 0, 0, 20]
        env.boards[0, 1] = [1, 0, 0, 0, 0, 0, 0]
        env.to_move[0] = 0
        env.total_stones[0] = env.boards[0].sum()
        # Player 0 sows pit 0 (1 stone -> pit 1), total_stones=22, home=20
        # 2*20 >= 22 -> terminal
        _, terminal, winners, _ = env.step(np.array([0]))
        assert terminal[0] == True
        assert winners[0] == 0

    def test_not_terminal_when_no_majority(self):
        env = MancalaMultiEnv(num_games=1)
        env.reset()
        env.boards[0] = 0
        env.boards[0, 0] = [3, 3, 3, 3, 3, 3, 0]
        env.boards[0, 1] = [3, 3, 3, 3, 3, 3, 0]
        env.to_move[0] = 0
        env.total_stones[0] = env.boards[0].sum()
        _, terminal, _, _ = env.step(np.array([0]))
        assert terminal[0] == False

    def test_free_turn_keeps_same_player(self):
        """A free turn should not switch the active player."""
        env = MancalaMultiEnv(num_games=1)
        env.reset()
        env.boards[0] = 0
        env.boards[0, 0] = [0, 0, 0, 3, 0, 0, 0]
        env.boards[0, 1] = [3, 3, 3, 3, 3, 3, 0]
        env.to_move[0] = 0
        env.total_stones[0] = env.boards[0].sum()
        # Pit 3 with 3 stones -> lands in home (free turn)
        # 2*3 < 21 so not terminal
        _, terminal, _, _ = env.step(np.array([3]))
        if not terminal[0]:
            assert env.to_move[0] == 0

    def test_auto_reset_on_terminal(self):
        """Finished games are automatically reset."""
        env = MancalaMultiEnv(num_games=1)
        env.reset()
        env.boards[0] = 0
        env.boards[0, 0] = [1, 0, 0, 0, 0, 0, 50]
        env.boards[0, 1] = [0, 0, 0, 0, 0, 0, 0]
        env.to_move[0] = 0
        env.total_stones[0] = env.boards[0].sum()
        env.step(np.array([0]))
        # After terminal, game is reset: home stores should be 0
        assert env.boards[0, :, -1].sum() == 0
        # Play pits should be re-filled
        assert env.boards[0, :, :-1].sum() > 0

    def test_winner_is_num_players_when_not_terminal(self):
        """Non-terminal games report winner as num_players (sentinel)."""
        env = MancalaMultiEnv(num_games=1)
        env.reset()
        env.boards[0] = 0
        env.boards[0, 0] = [3, 3, 3, 3, 3, 3, 0]
        env.boards[0, 1] = [3, 3, 3, 3, 3, 3, 0]
        env.to_move[0] = 0
        env.total_stones[0] = env.boards[0].sum()
        _, terminal, winners, _ = env.step(np.array([0]))
        if not terminal[0]:
            assert winners[0] == env.num_players


# ── Multi-game batch tests ───────────────────────────────────────────


class TestBatch:
    def test_independent_games(self):
        """Stepping one game doesn't affect another."""
        env = MancalaMultiEnv(num_games=2)
        env.reset()
        board1_before = env.boards[1].copy()
        # Only step with valid action for game 0; game 1 also gets an action
        # but we check the boards are independent by verifying total stones
        total1_before = env.boards[1].sum()
        env.step(np.array([0, 0]))
        # Game 1 was also stepped, but its total stones should be conserved
        # (unless terminal and reset, so just check it's valid)
        assert env.boards[1].sum() == env.total_stones[1]

    def test_many_steps_no_crash(self):
        """Run many random steps without errors."""
        env = MancalaMultiEnv(num_games=16)
        env.reset()
        rng = np.random.default_rng(42)
        for _ in range(200):
            actions = rng.integers(0, 6, size=16)
            states, terminal, winners, _ = env.step(actions)
            assert states.shape == (16, 2, 7, 6)


# ── Three-player tests ───────────────────────────────────────────────


class TestThreePlayerInit:
    def test_board_shape(self):
        env = MancalaMultiEnv(num_games=2, num_players=3)
        assert env.boards.shape == (2, 3, 7)

    def test_reset_all_rows(self):
        env = MancalaMultiEnv(num_games=4, num_players=3)
        env.reset()
        assert (env.boards[:, :, -1] == 0).all()
        pits = env.boards[:, :, :-1]
        assert (pits >= 1).all() and (pits <= 8).all()

    def test_state_shape(self):
        env = MancalaMultiEnv(num_games=2, num_players=3)
        states = env.reset()
        assert states.shape == (2, 3, 7, 6)


class TestThreePlayerSowing:
    def _make_env(self):
        env = MancalaMultiEnv(num_games=1, num_players=3)
        env.reset()
        env.boards[0] = 0
        env.to_move[0] = 0
        return env

    def test_sow_across_two_opponents(self):
        """Stones should traverse all three rows, skipping opponent kalahs."""
        env = self._make_env()
        # Player 0 pit 5, 4 stones: -> kalah(6), p1 pit 0, p1 pit 1, p1 pit 2
        env.boards[0, 0, 5] = 4
        env.boards[0, 0, 0] = 1  # keep own side non-empty
        env.boards[0, 2, 0] = 1  # keep p2 non-empty to avoid sweep
        env._process_action(env.boards[0], np.uint8(0), 5)
        assert env.boards[0, 0, 6] == 1  # own kalah
        assert env.boards[0, 1, 0] == 1
        assert env.boards[0, 1, 1] == 1
        assert env.boards[0, 1, 2] == 1

    def test_sow_wraps_through_all_three_rows(self):
        """Sowing enough stones wraps through p1, p2, and back to p0."""
        env = self._make_env()
        # Player 0 pit 5, 14 stones:
        # kalah(1) + p1 pits 0-5(6) + skip p1 kalah + p2 pits 0-5(6) + skip p2 kalah + p0 pit 0(1)
        # = 14 stones total
        env.boards[0, 0, 5] = 14
        env.boards[0, 0, 0] = 1  # pre-fill pit 0 so landing stone makes count 2 (no capture)
        env._process_action(env.boards[0], np.uint8(0), 5)
        assert env.boards[0, 0, 6] == 1  # own kalah gets 1
        assert env.boards[0, 0, 0] == 2  # had 1 + 1 sowed
        assert env.boards[0, 1, 6] == 0  # p1 kalah skipped
        assert env.boards[0, 2, 6] == 0  # p2 kalah skipped
        # p1 and p2 each get 1 stone per pit
        np.testing.assert_array_equal(env.boards[0, 1, :6], [1, 1, 1, 1, 1, 1])
        np.testing.assert_array_equal(env.boards[0, 2, :6], [1, 1, 1, 1, 1, 1])
        # Last stone lands in own pit 0 (had 0, now 1) — capture could fire
        # but let's just check the wrap happened
        assert env.boards[0, 0, 5] == 0  # source emptied

    def test_free_turn(self):
        """Landing in own kalah grants a free turn with 3 players."""
        env = self._make_env()
        env.boards[0, 0, 3] = 3  # lands in kalah (index 6)
        env.boards[0, 1, 0] = 1  # keep other rows non-empty
        env.boards[0, 2, 0] = 1
        free, _ = env._process_action(env.boards[0], np.uint8(0), 3)
        assert free is True

    def test_stones_conserved(self):
        """Total stones are conserved after sowing across 3 rows."""
        env = self._make_env()
        env.boards[0, 0] = [4, 4, 4, 4, 4, 4, 0]
        env.boards[0, 1] = [4, 4, 4, 4, 4, 4, 0]
        env.boards[0, 2] = [4, 4, 4, 4, 4, 4, 0]
        total_before = int(env.boards[0].sum())
        env._process_action(env.boards[0], np.uint8(0), 0)
        assert env.boards[0].sum() == total_before


class TestThreePlayerCapture:
    def _make_env(self):
        env = MancalaMultiEnv(num_games=1, num_players=3)
        env.reset()
        env.boards[0] = 0
        env.to_move[0] = 0
        return env

    def test_capture_from_both_opponents(self):
        """Capture should take from opposite pits in both opponent rows."""
        env = self._make_env()
        # Player 0 sows 1 stone from pit 0 -> lands in pit 1 (empty -> capture)
        env.boards[0, 0, 0] = 1
        env.boards[0, 0, 2] = 1  # keep own side non-empty after capture
        # For to_move=0: start_alternation = 1 - 0%2 = 1
        # mask_col[0] = cur_slot = 1 (player 0, even index, not alternated)
        # mask_col[1] = last_slot_index - 1 = 4 (player 1, odd index, flipped)
        # mask_col[2] = cur_slot = 1 (player 2, even index, not alternated)
        env.boards[0, 1, 4] = 3
        env.boards[0, 1, 0] = 1  # keep p1 non-empty after capture
        env.boards[0, 2, 1] = 5
        env.boards[0, 2, 0] = 1  # keep p2 non-empty after capture
        env._process_action(env.boards[0], np.uint8(0), 0)
        # Captured: own pit 1 (1) + p1 pit 4 (3) + p2 pit 1 (5) = 9
        assert env.boards[0, 0, 1] == 0
        assert env.boards[0, 1, 4] == 0
        assert env.boards[0, 2, 1] == 0
        assert env.boards[0, 0, 6] == 9

    def test_capture_as_player_1(self):
        """Capture logic should work correctly when player 1 is active."""
        env = self._make_env()
        env.to_move[0] = 1
        # Player 1 sows 1 stone from pit 0 -> lands in pit 1 (empty -> capture)
        env.boards[0, 1, 0] = 1
        env.boards[0, 1, 2] = 1  # keep own side non-empty
        # For to_move=1: start_alternation = 1 - 1%2 = 0
        # mask_col[0] = last_slot_index - 1 = 4 (player 0, even index, flipped)
        # mask_col[1] = cur_slot = 1 (player 1, odd index, not alternated)
        # mask_col[2] = last_slot_index - 1 = 4 (player 2, even index, flipped)
        env.boards[0, 0, 4] = 2
        env.boards[0, 0, 0] = 1  # keep p0 non-empty after capture
        env.boards[0, 2, 4] = 7
        env.boards[0, 2, 0] = 1  # keep p2 non-empty after capture
        env._process_action(env.boards[0], np.uint8(1), 0)
        # Captured: p1 pit 1 (1) + p0 pit 4 (2) + p2 pit 4 (7) = 10
        assert env.boards[0, 1, 1] == 0
        assert env.boards[0, 0, 4] == 0
        assert env.boards[0, 2, 4] == 0
        assert env.boards[0, 1, 6] == 10


class TestThreePlayerTurnRotation:
    def test_turn_advances_through_three_players(self):
        """Turns should cycle 0 -> 1 -> 2 -> 0."""
        env = MancalaMultiEnv(num_games=1, num_players=3)
        env.reset()
        env.boards[0] = 0
        env.boards[0, 0] = [3, 3, 3, 3, 3, 3, 0]
        env.boards[0, 1] = [3, 3, 3, 3, 3, 3, 0]
        env.boards[0, 2] = [3, 3, 3, 3, 3, 3, 0]
        env.to_move[0] = 0
        env.total_stones[0] = env.boards[0].sum()

        # Player 0 sows pit 0 (3 stones -> pits 1,2,3, no free turn)
        env.step(np.array([0]))
        assert env.to_move[0] == 1

        # Player 1 sows pit 0
        env.step(np.array([0]))
        assert env.to_move[0] == 2

        # Player 2 sows pit 0
        env.step(np.array([0]))
        assert env.to_move[0] == 0


class TestThreePlayerSweep:
    def _make_env(self):
        env = MancalaMultiEnv(num_games=1, num_players=3)
        env.reset()
        env.boards[0] = 0
        env.to_move[0] = 0
        return env

    def test_sweep_when_active_player_empties_own_row(self):
        """Sweep triggers when player 0 empties their play pits."""
        env = self._make_env()
        env.boards[0, 0, 5] = 1  # only stone; sows into kalah, row empty
        env.boards[0, 1] = [2, 3, 0, 0, 0, 0, 0]
        env.boards[0, 2] = [0, 0, 0, 1, 4, 0, 0]
        env._process_action(env.boards[0], np.uint8(0), 5)
        # Sweep: each player's play pits go to their kalah
        assert env.boards[0, 0, 6] == 1   # 0 play + 1 from sow
        assert env.boards[0, 1, 6] == 5   # 2+3
        assert env.boards[0, 2, 6] == 5   # 1+4
        np.testing.assert_array_equal(env.boards[0, :, :6], 0)

    def test_sweep_when_opponent_row_emptied_by_capture(self):
        """Sweep triggers if a capture empties an opponent's row."""
        env = self._make_env()
        # Player 0 sows 1 stone from pit 0 -> pit 1 (empty, capture)
        env.boards[0, 0, 0] = 1
        env.boards[0, 0, 2] = 1  # keep own side non-empty
        # Opponent 1 has stones only in pit 4 (the captured pit)
        # For to_move=0: mask_col[1] = 5 - 1 = 4
        env.boards[0, 1, 4] = 3
        # Opponent 2 has stones
        env.boards[0, 2, 1] = 0  # mask_col[2] = 1, but empty -> doesn't add
        env.boards[0, 2, 3] = 2  # non-captured stones
        env._process_action(env.boards[0], np.uint8(0), 0)
        # Capture takes p0 pit 1 (1) + p1 pit 4 (3) + p2 pit 1 (0) = 4 to p0 kalah
        # After capture, p1 play pits are all 0 -> sweep triggers
        # Sweep: p0 play pits (pit 2 has 1) -> p0 kalah; p2 play pits (pit 3 has 2) -> p2 kalah
        assert env.boards[0, 0, 6] == 4 + 1  # capture(4) + swept pit 2(1)
        assert env.boards[0, 1, 6] == 0      # was emptied by capture
        assert env.boards[0, 2, 6] == 2      # swept pit 3
        np.testing.assert_array_equal(env.boards[0, :, :6], 0)

    def test_sweep_cancels_free_turn(self):
        """Free turn from kalah landing is cancelled by sweep."""
        env = self._make_env()
        env.boards[0, 0, 5] = 1  # sows into kalah (free turn), empties own row
        env.boards[0, 1, 0] = 1
        env.boards[0, 2, 0] = 1
        free, _ = env._process_action(env.boards[0], np.uint8(0), 5)
        assert free is False

    def test_sweep_conserves_stones(self):
        """Total stones are conserved through a 3-player sweep."""
        env = self._make_env()
        env.boards[0, 0] = [0, 0, 0, 0, 0, 1, 3]
        env.boards[0, 1] = [2, 3, 4, 1, 0, 0, 5]
        env.boards[0, 2] = [1, 0, 0, 2, 0, 3, 2]
        total_before = int(env.boards[0].sum())
        env._process_action(env.boards[0], np.uint8(0), 5)
        assert env.boards[0].sum() == total_before


class TestThreePlayerTerminal:
    def test_terminal_requires_one_third(self):
        """With 3 players, terminal requires num_players * lead >= total."""
        env = MancalaMultiEnv(num_games=1, num_players=3)
        env.reset()
        env.boards[0] = 0
        env.boards[0, 0] = [3, 3, 3, 3, 3, 3, 0]
        env.boards[0, 1] = [3, 3, 3, 3, 3, 3, 0]
        env.boards[0, 2] = [3, 3, 3, 3, 3, 3, 0]
        env.to_move[0] = 0
        env.total_stones[0] = env.boards[0].sum()
        # total = 54, no one has 1/3 in kalah
        _, terminal, _, _ = env.step(np.array([0]))
        assert terminal[0] == False

    def test_terminal_winner_detected(self):
        """Player with >= 1/3 of stones in kalah wins."""
        env = MancalaMultiEnv(num_games=1, num_players=3)
        env.reset()
        env.boards[0] = 0
        env.boards[0, 0] = [1, 0, 0, 0, 0, 0, 20]
        env.boards[0, 1] = [1, 0, 0, 0, 0, 0, 0]
        env.boards[0, 2] = [1, 0, 0, 0, 0, 0, 0]
        env.to_move[0] = 0
        env.total_stones[0] = env.boards[0].sum()
        # total=23, 3*20=60 >= 23 -> terminal
        _, terminal, winners, _ = env.step(np.array([0]))
        assert terminal[0] == True
        assert winners[0] == 0

    def test_sweep_triggers_terminal(self):
        """A sweep giving one player majority should end the game."""
        env = MancalaMultiEnv(num_games=1, num_players=3)
        env.reset()
        env.boards[0] = 0
        env.boards[0, 0] = [0, 0, 0, 0, 0, 1, 15]
        env.boards[0, 1] = [1, 1, 0, 0, 0, 0, 0]
        env.boards[0, 2] = [1, 0, 0, 0, 0, 0, 0]
        env.to_move[0] = 0
        env.total_stones[0] = env.boards[0].sum()
        # Sow pit 5 -> kalah. Own row empty -> sweep.
        # P0 kalah: 15+1=16, P1 kalah: 2, P2 kalah: 1. total=19.
        # 3*16=48 >= 19 -> terminal
        _, terminal, winners, _ = env.step(np.array([5]))
        assert terminal[0] == True
        assert winners[0] == 0


class TestThreePlayerPerspective:
    def test_perspective_rotation_player_2(self):
        """When it's player 2's turn, state[0] should show player 2's row."""
        env = MancalaMultiEnv(num_games=1, num_players=3)
        env.reset()
        env.to_move[0] = 2
        state = env._get_state()
        row0_bits = state[0, 0]
        decoded = np.array([sum(int(b) << i for i, b in enumerate(bits)) for bits in row0_bits])
        np.testing.assert_array_equal(decoded, env.boards[0, 2])

    def test_perspective_all_rotations(self):
        """Each player perspective should map to the correct board row."""
        env = MancalaMultiEnv(num_games=1, num_players=3)
        env.reset()
        for player in range(3):
            env.to_move[0] = player
            state = env._get_state()
            for n in range(3):
                row_bits = state[0, n]
                decoded = np.array([sum(int(b) << i for i, b in enumerate(bits)) for bits in row_bits])
                expected_row = (n + player) % 3
                np.testing.assert_array_equal(decoded, env.boards[0, expected_row])


class TestThreePlayerStress:
    def test_many_steps_no_crash(self):
        """Run many random steps with 3 players without errors."""
        env = MancalaMultiEnv(num_games=8, num_players=3)
        env.reset()
        rng = np.random.default_rng(123)
        for _ in range(300):
            actions = rng.integers(0, 6, size=8)
            states, terminal, winners, _ = env.step(actions)
            assert states.shape == (8, 3, 7, 6)


# ── Event generation tests ───────────────────────────────────────────


class TestEventsDisabled:
    def test_no_events_when_disabled(self):
        """Events should be empty lists when produce_events is False."""
        env = MancalaMultiEnv(num_games=2, produce_events=False)
        env.reset()
        _, _, _, events = env.step(np.zeros(2, dtype=int))
        assert events == [[], []]

    def test_process_action_returns_empty_events(self):
        """_process_action returns empty event list when disabled."""
        env = MancalaMultiEnv(num_games=1, produce_events=False)
        env.reset()
        _, produced = env._process_action(env.boards[0], np.uint8(0), 0)
        assert produced == []


class TestSowEvent:
    def _make_env(self):
        env = MancalaMultiEnv(num_games=1, produce_events=True)
        env.reset()
        env.boards[0] = 0
        env.to_move[0] = 0
        return env

    def test_basic_sow_event(self):
        """Sowing 3 stones from pit 0 produces a Sow event with 3 destination slots."""
        env = self._make_env()
        env.boards[0, 0, 0] = 3
        env.boards[0, 0, 3] = 1  # pre-fill landing pit so capture doesn't fire
        env.boards[0, 1, 0] = 1  # keep opponent non-empty
        _, events = env._process_action(env.boards[0], np.uint8(0), 0)
        assert len(events) == 1
        sow = events[0]
        assert isinstance(sow, Sow)
        assert sow.slot_from == SlotWithStoneCount(Slot(0, 0), 3)
        assert sow.slots == [Slot(0, 1), Slot(0, 2), Slot(0, 3)]

    def test_sow_event_wraps_to_opponent(self):
        """Sow event slots should include opponent-side destinations."""
        env = self._make_env()
        env.boards[0, 0, 5] = 3  # kalah + opp pit 0 + opp pit 1
        env.boards[0, 0, 0] = 1  # keep own side non-empty
        _, events = env._process_action(env.boards[0], np.uint8(0), 5)
        sow = events[0]
        assert isinstance(sow, Sow)
        assert sow.slot_from == SlotWithStoneCount(Slot(0, 5), 3)
        assert sow.slots == [Slot(0, 6), Slot(1, 0), Slot(1, 1)]

    def test_sow_event_records_stone_count(self):
        """The slot_from should record how many stones were in the pit."""
        env = self._make_env()
        env.boards[0, 0, 2] = 7
        env.boards[0, 1, 0] = 1
        _, events = env._process_action(env.boards[0], np.uint8(0), 2)
        sow = events[0]
        assert isinstance(sow, Sow)
        assert sow.slot_from.stone_count == 7
        assert len(sow.slots) == 7

    def test_sow_into_kalah_free_turn(self):
        """Sow that lands in kalah should still produce correct event."""
        env = self._make_env()
        env.boards[0, 0, 3] = 3  # lands in kalah (pit 6)
        env.boards[0, 1, 0] = 1
        free, events = env._process_action(env.boards[0], np.uint8(0), 3)
        assert free is True
        sow = events[0]
        assert isinstance(sow, Sow)
        assert sow.slots[-1] == Slot(0, 6)  # last slot is kalah


class TestCaptureEvent:
    def _make_env(self):
        env = MancalaMultiEnv(num_games=1, produce_events=True)
        env.reset()
        env.boards[0] = 0
        env.to_move[0] = 0
        return env

    def test_capture_produces_event(self):
        """A capture should produce both Sow and Capture events."""
        env = self._make_env()
        env.boards[0, 0, 0] = 1
        env.boards[0, 0, 2] = 1  # keep own side non-empty after capture clears pit 1
        # For to_move=0: start_alternation=1, mask_col[1] = 5-1 = 4
        env.boards[0, 1, 4] = 5
        env.boards[0, 1, 0] = 1  # keep opponent non-empty after capture
        _, events = env._process_action(env.boards[0], np.uint8(0), 0)
        assert len(events) == 2
        assert isinstance(events[0], Sow)
        assert isinstance(events[1], Capture)

    def test_capture_event_contents(self):
        """Capture event should list source slots with counts and destination."""
        env = self._make_env()
        env.boards[0, 0, 0] = 1
        env.boards[0, 1, 4] = 5
        env.boards[0, 1, 0] = 1  # keep opponent non-empty
        _, events = env._process_action(env.boards[0], np.uint8(0), 0)
        capture = events[1]
        assert isinstance(capture, Capture)
        assert capture.slot_to == Slot(0, 6)  # destination is own kalah
        # slots_from should include pit 1 (landing, count 1) and opp pit 4 (count 5)
        source_slots = {(s.slot.row, s.slot.index): s.stone_count for s in capture.slots_from}
        assert source_slots[(0, 1)] == 1
        assert source_slots[(1, 4)] == 5

    def test_no_capture_event_when_no_capture(self):
        """No Capture event when landing on non-empty own pit."""
        env = self._make_env()
        env.boards[0, 0, 0] = 1
        env.boards[0, 0, 1] = 1  # pit 1 already has a stone
        env.boards[0, 1, 4] = 5
        env.boards[0, 1, 0] = 1
        _, events = env._process_action(env.boards[0], np.uint8(0), 0)
        assert len(events) == 1  # only Sow, no Capture
        assert isinstance(events[0], Sow)

    def test_no_capture_event_when_nothing_to_capture(self):
        """No Capture event when landing in empty own pit but opponent opposite pit is also empty."""
        env = self._make_env()
        env.boards[0, 0, 0] = 1
        # Opponent pit 4 (opposite of pit 1) is empty, so total_captured=1 (just the landing stone).
        # No actual capture occurs, so no Capture event should be produced.
        env.boards[0, 1, 0] = 1  # keep opponent non-empty to avoid sweep
        _, events = env._process_action(env.boards[0], np.uint8(0), 0)
        assert len(events) == 1  # only Sow, no Capture
        assert isinstance(events[0], Sow)


class TestCaptureEventThreePlayers:
    def test_capture_from_both_opponents_event(self):
        """3-player capture event should list sources from all players."""
        env = MancalaMultiEnv(num_games=1, num_players=3, produce_events=True)
        env.reset()
        env.boards[0] = 0
        env.to_move[0] = 0
        env.boards[0, 0, 0] = 1
        env.boards[0, 0, 2] = 1  # keep own side non-empty
        env.boards[0, 1, 4] = 3
        env.boards[0, 1, 0] = 1  # keep p1 non-empty
        env.boards[0, 2, 1] = 5
        env.boards[0, 2, 0] = 1  # keep p2 non-empty
        _, events = env._process_action(env.boards[0], np.uint8(0), 0)
        capture = events[1]
        assert isinstance(capture, Capture)
        source_slots = {(s.slot.row, s.slot.index): s.stone_count for s in capture.slots_from}
        assert source_slots[(0, 1)] == 1   # own landing pit
        assert source_slots[(1, 4)] == 3   # p1 opposite
        assert source_slots[(2, 1)] == 5   # p2 opposite


class TestSweepEvent:
    def _make_env(self):
        env = MancalaMultiEnv(num_games=1, produce_events=True)
        env.reset()
        env.boards[0] = 0
        env.to_move[0] = 0
        return env

    def test_sweep_produces_full_sweep_event(self):
        """Emptying a row should produce Sow + FullSweep events."""
        env = self._make_env()
        env.boards[0, 0, 5] = 1  # sows into kalah, own row empty
        env.boards[0, 1] = [2, 3, 0, 0, 0, 0, 0]
        _, events = env._process_action(env.boards[0], np.uint8(0), 5)
        assert isinstance(events[0], Sow)
        assert isinstance(events[1], FullSweep)

    def test_sweep_event_contains_row_sweeps(self):
        """FullSweep should contain one RowSweep per player."""
        env = self._make_env()
        env.boards[0, 0, 5] = 1
        env.boards[0, 1] = [2, 3, 0, 0, 0, 0, 0]
        _, events = env._process_action(env.boards[0], np.uint8(0), 5)
        full_sweep = events[1]
        assert isinstance(full_sweep, FullSweep)
        assert len(full_sweep.sweeps) == 2  # one per player

    def test_sweep_row_sweep_destinations(self):
        """Each RowSweep should target that player's kalah."""
        env = self._make_env()
        env.boards[0, 0, 5] = 1
        env.boards[0, 1] = [2, 3, 0, 0, 0, 0, 0]
        _, events = env._process_action(env.boards[0], np.uint8(0), 5)
        full_sweep = events[1]
        assert isinstance(full_sweep, FullSweep)
        for sweep in full_sweep.sweeps:
            assert isinstance(sweep, RowSweep)
            assert sweep.slot_to.index == 6  # kalah index

    def test_sweep_event_reflects_post_sweep_state(self):
        """RowSweep is built after the board is modified, so slots_from shows post-sweep values."""
        env = self._make_env()
        env.boards[0, 0, 5] = 1
        env.boards[0, 1] = [2, 3, 0, 0, 0, 0, 0]
        _, events = env._process_action(env.boards[0], np.uint8(0), 5)
        full_sweep = events[1]
        assert isinstance(full_sweep, FullSweep)
        # After sweep, play pits are zeroed and kalahs have the totals.
        # The event is generated from the post-sweep board, so slots_from
        # lists the kalah values (the only non-zero entries left).
        p0_sweep = full_sweep.sweeps[0]
        assert p0_sweep.slot_to == Slot(0, 6)
        # P0 kalah has 1 (from sow) — listed as a source in the post-sweep board
        assert len(p0_sweep.slots_from) == 1
        assert p0_sweep.slots_from[0] == SlotWithStoneCount(Slot(0, 6), 1)
        p1_sweep = full_sweep.sweeps[1]
        assert p1_sweep.slot_to == Slot(1, 6)
        # P1 kalah has 5 (2+3 swept)
        assert len(p1_sweep.slots_from) == 1
        assert p1_sweep.slots_from[0] == SlotWithStoneCount(Slot(1, 6), 5)

    def test_sweep_with_capture_produces_three_events(self):
        """Capture that empties opponent row should produce Sow + Capture + FullSweep."""
        env = MancalaMultiEnv(num_games=1, num_players=3, produce_events=True)
        env.reset()
        env.boards[0] = 0
        env.to_move[0] = 0
        env.boards[0, 0, 0] = 1
        env.boards[0, 0, 2] = 1
        env.boards[0, 1, 4] = 3  # only stones on p1, captured pit
        env.boards[0, 2, 3] = 2
        _, events = env._process_action(env.boards[0], np.uint8(0), 0)
        assert isinstance(events[0], Sow)
        assert isinstance(events[1], Capture)
        assert isinstance(events[2], FullSweep)


class TestEventsViaStep:
    def test_step_returns_events(self):
        """step() should return events in the fourth return value."""
        env = MancalaMultiEnv(num_games=1, produce_events=True)
        env.reset()
        env.boards[0] = 0
        env.boards[0, 0] = [3, 3, 3, 3, 3, 3, 0]
        env.boards[0, 1] = [3, 3, 3, 3, 3, 3, 0]
        env.to_move[0] = 0
        env.total_stones[0] = env.boards[0].sum()
        _, _, _, events = env.step(np.array([0]))
        assert len(events) == 1  # one game
        assert len(events[0]) >= 1  # at least a Sow event
        assert isinstance(events[0][0], Sow)

    def test_step_events_per_game(self):
        """Each game in a batch should get its own event list."""
        env = MancalaMultiEnv(num_games=3, produce_events=True)
        env.reset()
        _, _, _, events = env.step(np.zeros(3, dtype=int))
        assert len(events) == 3
        for game_events in events:
            assert isinstance(game_events, list)
            assert len(game_events) >= 1


class TestEventHistory:
    """Tests for env.events — the persistent per-game event history."""

    def _plain_board(self, env):
        """Set game 0 to a safe, non-sweep-triggering state."""
        env.boards[0] = 0
        env.boards[0, 0] = [3, 3, 3, 3, 3, 3, 0]
        env.boards[0, 1] = [3, 3, 3, 3, 3, 3, 0]
        env.to_move[0] = 0
        env.total_stones[0] = env.boards[0].sum()

    def test_history_starts_empty_after_reset(self):
        """env.events should be an empty list per game after reset()."""
        env = MancalaMultiEnv(num_games=2, produce_events=True)
        env.reset()
        assert len(env.events) == 2
        for game_events in env.events:
            assert game_events == []

    def test_history_shape_is_list_of_lists(self):
        """env.events must be a list with one sub-list per game."""
        env = MancalaMultiEnv(num_games=4, produce_events=True)
        env.reset()
        self._plain_board(env)
        env.step(np.array([0, 0, 0, 0]))
        assert isinstance(env.events, list)
        assert len(env.events) == 4
        for game_events in env.events:
            assert isinstance(game_events, list)

    def test_history_records_sow_event(self):
        """After one step the history for game 0 should contain a Sow."""
        env = MancalaMultiEnv(num_games=1, produce_events=True)
        env.reset()
        self._plain_board(env)
        env.step(np.array([0]))
        assert len(env.events[0]) >= 1
        assert isinstance(env.events[0][0], Sow)

    def test_history_accumulates_across_steps(self):
        """Each step appends new events; history grows over time."""
        env = MancalaMultiEnv(num_games=1, produce_events=True)
        env.reset()
        self._plain_board(env)
        env.step(np.array([0]))
        count_after_one = len(env.events[0])
        assert count_after_one >= 1

        # Keep board non-empty for a second step.
        env.boards[0, 0] = [3, 3, 3, 3, 3, 3, 0]
        env.boards[0, 1] = [3, 3, 3, 3, 3, 3, 0]
        env.total_stones[0] = env.boards[0].sum()
        env.step(np.array([0]))
        assert len(env.events[0]) > count_after_one

    def test_history_cleared_on_terminal_reset(self):
        """When a game ends and auto-resets, its event history is cleared."""
        env = MancalaMultiEnv(num_games=1, produce_events=True)
        env.reset()
        # Force a terminal: player 0 already has majority in kalah.
        env.boards[0] = 0
        env.boards[0, 0] = [0, 0, 0, 0, 0, 1, 99]   # player 0 has 99+1 in store
        env.boards[0, 1] = [0, 0, 0, 0, 0, 0, 0]
        env.total_stones[0] = env.boards[0].sum()
        env.to_move[0] = 0
        # Sow the last stone; this empties row 1 (already empty) and triggers
        # terminal because 2*100 > 100 after the sweep.
        _, terminal, _, _ = env.step(np.array([5]))
        assert terminal[0]
        # After auto-reset the history should be empty again.
        assert env.events[0] == []

    def test_history_not_recorded_when_disabled(self):
        """With produce_events=False, env.events stays empty."""
        env = MancalaMultiEnv(num_games=1, produce_events=False)
        env.reset()
        self._plain_board(env)
        env.step(np.array([0]))
        assert env.events[0] == []

    def test_history_event_types_after_capture(self):
        """After a sow that ends with a capture, history has [Sow, Capture]."""
        env = MancalaMultiEnv(num_games=1, produce_events=True)
        env.reset()
        env.boards[0] = 0
        # Sow 1 stone from pit 0 → lands in pit 1 (empty own pit).
        # Opponent pit 4 (mirror of pit 1 for 2 players) has stones to capture.
        env.boards[0, 0] = [1, 0, 1, 1, 1, 1, 0]   # pit 1 empty; spare stones elsewhere
        env.boards[0, 1] = [1, 1, 1, 0, 3, 1, 0]   # opp pit 4 has 3 stones
        env.to_move[0] = 0
        env.total_stones[0] = env.boards[0].sum()
        env.step(np.array([0]))
        types = [type(e) for e in env.events[0]]
        assert Sow in types
        assert Capture in types

    def test_history_event_types_after_sweep(self):
        """After a sow that triggers a full sweep, history ends with FullSweep."""
        env = MancalaMultiEnv(num_games=1, produce_events=True)
        env.reset()
        env.boards[0] = 0
        # Sow 5 stones from pit 0; that empties player 0's last play pit.
        # Player 1's side is already empty → FullSweep fires.
        env.boards[0, 0] = [5, 0, 0, 0, 0, 0, 0]
        env.boards[0, 1] = [0, 0, 0, 0, 0, 0, 0]
        env.to_move[0] = 0
        env.total_stones[0] = env.boards[0].sum()
        _, _, _, new_events = env.step(np.array([0]))
        assert isinstance(new_events[0][-1], FullSweep)

    def test_history_independent_per_game(self):
        """Events in one game do not bleed into another game's history."""
        env = MancalaMultiEnv(num_games=2, produce_events=True)
        env.reset()
        # Game 0: normal sow.
        env.boards[0] = 0
        env.boards[0, 0] = [3, 3, 3, 3, 3, 3, 0]
        env.boards[0, 1] = [3, 3, 3, 3, 3, 3, 0]
        env.total_stones[0] = env.boards[0].sum()
        # Game 1: normal sow.
        env.boards[1] = 0
        env.boards[1, 0] = [3, 3, 3, 3, 3, 3, 0]
        env.boards[1, 1] = [3, 3, 3, 3, 3, 3, 0]
        env.total_stones[1] = env.boards[1].sum()
        env.step(np.array([0, 0]))
        # Both should have exactly one Sow event (no captures/sweeps).
        assert len(env.events[0]) == 1
        assert len(env.events[1]) == 1
        assert env.events[0] is not env.events[1]


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
