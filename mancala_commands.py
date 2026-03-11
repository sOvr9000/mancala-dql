
# Dataclasses for actions used by the simulation model and renderer.

from dataclasses import dataclass



@dataclass(frozen=True)
class Slot:
    row: int
    index: int

@dataclass(frozen=True)
class SlotWithStoneCount:
    slot: Slot
    stone_count: int

@dataclass(frozen=True)
class Sow:
    slot_from: SlotWithStoneCount
    slots: list[Slot] # Doesn't include slot_from

@dataclass(frozen=True)
class Capture:
    slots_from: list[SlotWithStoneCount]
    slot_to: Slot

@dataclass(frozen=True)
class RowSweep:
    slots_from: list[SlotWithStoneCount]
    slot_to: Slot

@dataclass(frozen=True)
class FullSweep:
    sweeps: list[RowSweep]



# Types generated in MancalaMultiEnv.events.
ActionEvent = Sow | Capture | FullSweep


