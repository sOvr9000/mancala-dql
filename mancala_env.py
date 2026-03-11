
import numpy as np

from mancala_util import ints_to_bit_arrays
from mancala_commands import Slot, SlotWithStoneCount, RowSweep, Sow, Capture, FullSweep, ActionEvent



class MancalaMultiEnv:
    '''
    Simulates multiple concurrent Mancala games.
    '''
    
    def __init__(self,
        num_games: int = 1024,
        slots_per_side: int = 7,
        num_players: int = 2,
        random_seed: int|None = None,
        produce_events: bool = False,
    ):
        '''
        Initialize the environments.
        '''
        self.num_games = num_games
        self.slots_per_side = slots_per_side
        self.num_players = num_players
        self.random_seed = random_seed
        self.produce_events = produce_events

        self.boards = np.empty((num_games, num_players, slots_per_side), dtype=np.uint8)
        self.to_move = np.empty((num_games,), dtype=np.uint8)
        self.total_stones = np.empty((num_games,), dtype=np.uint8)
        self.state_shape = self.num_games, self.num_players, self.slots_per_side, 6

        self.rng = np.random.default_rng(seed = random_seed)
        self.events: list[list[ActionEvent]] = [[] for _ in range(num_games)]

        # Kalah ("store") slot index for each row
        self.kalah_slot_index = self.slots_per_side - 1

        # Last non-kalah slot index for each row
        self.last_slot_index = self.kalah_slot_index - 1

    def _get_state(self) -> np.ndarray:
        '''
        Return the states of each game.
        '''
        arr = np.empty(self.state_shape)
        for idx, (board, to_move) in enumerate(zip(self.boards, self.to_move)):
            for n in range(self.num_players):
                n_offset = (n + to_move) % self.num_players
                arr[idx, n] = ints_to_bit_arrays(board[n_offset])
        return arr

    def _reset(self, idx: int):
        '''
        Reset a game to a new random initial state, disregarding potential unfairness.
        '''
        self.boards[idx, :, :-1] = self.rng.integers(1, 9, size=(self.num_players, self.slots_per_side - 1), dtype=np.uint8)
        self.boards[idx, :, -1] = 0
        self.to_move[idx] = 0
        self.total_stones[idx] = self.boards[idx].sum()
        self.events[idx].clear()
    
    def reset(self) -> np.ndarray:
        '''
        Reset each game to a random initial state.
        '''
        for idx in range(self.num_games):
            self._reset(idx)
        return self._get_state()

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[list[ActionEvent]]]:
        '''
        Step through all environments, executing one action in each.
        
        Produce an event matching what happened.
        '''
        terminal = np.empty((self.num_games,), dtype=bool)
        winners = np.empty((self.num_games,), dtype=np.uint8)
        new_events = [[] for _ in range(self.num_games)]

        for idx, (board, to_move, total_stones, action) in enumerate(zip(self.boards, self.to_move, self.total_stones, actions)):
            free_turn, produced_events = self._process_action(board, to_move, action)
            
            if self.produce_events:
                new_events[idx].extend(produced_events)

            if not free_turn:
                self.to_move[idx] = (to_move + 1) % self.num_players

            lead_player = board[:, -1].argmax()
            lead = board[lead_player, -1]
            is_terminal = self.num_players * lead > total_stones
            terminal[idx] = is_terminal

            if is_terminal:
                winners[idx] = lead_player
                self._reset(idx)
            else:
                winners[idx] = self.num_players
                self.events[idx].extend(produced_events)

        new_states = self._get_state()
        
        return new_states, terminal, winners, new_events

    def _process_action(self, board: np.ndarray, to_move: np.uint8, action: int) -> tuple[bool, list[ActionEvent]]:
        '''
        Distribute stones from a slot around the board.
        '''
        cur_row = int(to_move)
        cur_slot_idx = action
        stones_in_slot = board[cur_row, cur_slot_idx]

        if self.produce_events:
            slot = Slot(cur_row, action)
            slot_with_count = SlotWithStoneCount(slot, stones_in_slot)

        produced_events = []
        sow_slots = []
        board[cur_row, cur_slot_idx] = 0
        
        for _ in range(stones_in_slot):
            cur_slot_idx += 1
            wrap_idx = self.kalah_slot_index if cur_row == to_move else self.last_slot_index
            if cur_slot_idx > wrap_idx:
                cur_slot_idx = 0
                cur_row = (cur_row + 1) % self.num_players

            board[cur_row, cur_slot_idx] += 1
            sow_slots.append(Slot(cur_row, cur_slot_idx))
        
        free_turn = cur_slot_idx == self.kalah_slot_index
        
        if self.produce_events:
            produced_events.append(Sow(slot_with_count, sow_slots)) # type: ignore
        
        # Check for captures.
        if cur_row == to_move and cur_slot_idx < self.kalah_slot_index:
            if board[cur_row, cur_slot_idx] == 1:
                # A capture can occur.
                mask_row = np.arange(self.num_players, dtype=int)
                mask_col = np.empty((self.num_players,), dtype=int)
                mask_col.fill(cur_slot_idx)
                
                # Alternate orientations of the rows.
                start_alternation = 1 - to_move % 2
                mask_col[start_alternation::2] = self.last_slot_index - mask_col[start_alternation::2]
                
                total_captured = board[mask_row, mask_col].sum()
                if total_captured > 1:
                    if self.produce_events:
                        slots_from = [
                            SlotWithStoneCount(Slot(row, col), int(board[row, col]))
                            for row, col in zip(mask_row, mask_col)
                            if board[row, col] > 0
                        ]
                        produced_events.append(Capture(slots_from, Slot(cur_row, self.kalah_slot_index)))
                    board[mask_row, mask_col] = 0
                    board[cur_row, self.kalah_slot_index] += total_captured

        # Check for empty rows (terminate game if any).
        if any(np.all(row == 0) for row in board[:, :-1]):
            free_turn = False
            board[:, -1] += board[:, :-1].sum(axis=1)
            board[:, :-1] = 0
            
            if self.produce_events:
                sweeps = [
                    RowSweep(
                        [
                            SlotWithStoneCount(Slot(row, idx), val)
                            for idx, val in enumerate(stone_counts)
                            if val > 0
                        ],
                        Slot(row, self.kalah_slot_index)
                    )
                    for row, stone_counts in enumerate(board)
                ]
                produced_events.append(FullSweep(sweeps))

        return free_turn, produced_events
    
    def is_action_valid(self, board: np.ndarray, to_move: np.uint8, action: int) -> bool:
        '''
        Return whether an action is valid.
        '''
        if action < 0 or action > self.last_slot_index:
            return False
        return board[to_move, action] > 0

    def get_valid_action_mask(self, board: np.ndarray, to_move: np.uint8) -> np.ndarray:
        '''
        Return a boolean array indicating which actions are valid.
        '''
        return board[to_move, :-1] > 0

    def get_valid_action_masks(self) -> np.ndarray:
        '''
        Return a boolean mask (num_games, slots_per_side - 1) of legal pit actions for the current player in each game.
        '''
        return self.boards[np.arange(self.num_games), self.to_move, :-1] > 0



if __name__ == '__main__':
    env = MancalaMultiEnv()
    states = env.reset()
    
    print(env.boards[0])
    print(states[0])
    print(f'Turn: {env.to_move[0]}')
    new_states, terminal, winners, _ = env.step(np.array([0]))
    print(env.boards[0])
    print(new_states[0])
    print(f'Turn: {env.to_move[0]}')

