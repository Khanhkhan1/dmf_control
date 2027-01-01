from __future__ import annotations

import threading
import time
from typing import Callable

from dmf_control.engine import Engine
from dmf_control.serial_link import SerialLink

SENSING_SETTLE_DELAY_S = 1.0


class StateMachine:
    def __init__(
        self,
        engine: Engine,
        serial: SerialLink,
        sensing_electrode_id: int,
        reservoir_electrode_ids: list[int],
        abort: threading.Event | None = None,
    ) -> None:
        self._engine = engine
        self._serial = serial
        self._sensing_electrode_id = sensing_electrode_id
        self._reservoirs = set(reservoir_electrode_ids)
        self._abort = abort

    def _check_abort(self) -> None:
        if self._abort is not None and self._abort.is_set():
            raise RuntimeError("Aborted")

    def emergency_reset(self) -> None:
        self._serial.all_off()
        self._serial.set_led(False)

    def run_merge_pairs(
        self,
        droplet_ids: list[int],
        move_timeout_ms: int = 10000,
        on_step: Callable[[str], None] | None = None,
        pairs: list[tuple[int, int]] | None = None,
        on_lux: Callable[[list[int], float | None], None] | None = None,
        sense: bool = True,
    ) -> list[float | None]:
        if pairs is None and (len(droplet_ids) < 2 or len(droplet_ids) % 2):
            raise ValueError("Pairs mode needs an even number of droplets (>= 2).")
        if pairs is not None and sorted(d for pair in pairs for d in pair) != sorted(droplet_ids):
            raise ValueError("Each droplet must be in exactly one pair.")
        starts = self._start_pads(droplet_ids)
        if pairs is None:
            pairs = self._closest_pairs(droplet_ids, starts)

        results = []
        for index, (droplet_a, droplet_b) in enumerate(pairs, start=1):
            self._step(on_step, f"Pair {index}/{len(pairs)}: merging droplets {droplet_a} and {droplet_b}...")
            merged = self._merge([droplet_a, droplet_b], move_timeout_ms)
            if sense:
                lux = self._sense(merged, move_timeout_ms, on_step)
                results.append(lux)
                if on_lux is not None:
                    on_lux([droplet_a, droplet_b], lux)
            if index < len(pairs):
                self._return_home(merged, starts, move_timeout_ms, on_step, " to clear the way for the next pair")
            elif not sense:
                self._return_home(merged, starts, move_timeout_ms, on_step)
        return results

    def run_merge_all(
        self,
        droplet_ids: list[int],
        move_timeout_ms: int = 10000,
        on_step: Callable[[str], None] | None = None,
        on_lux: Callable[[list[int], float | None], None] | None = None,
        sense: bool = True,
    ) -> list[float | None]:
        if len(droplet_ids) < 2:
            raise ValueError("At least 2 droplets are needed.")
        starts = None if sense else self._start_pads(droplet_ids)
        self._step(on_step, f"Merging {len(droplet_ids)} droplets...")
        merged = self._merge(droplet_ids, move_timeout_ms)
        if starts is not None:
            self._return_home(merged, starts, move_timeout_ms, on_step)
            return []
        lux = self._sense(merged, move_timeout_ms, on_step)
        if on_lux is not None:
            on_lux(list(droplet_ids), lux)
        return [lux]

    @staticmethod
    def _step(on_step: Callable[[str], None] | None, message: str) -> None:
        if on_step is not None:
            on_step(message)

    def _start_pads(self, droplet_ids: list[int]) -> dict[int, int]:
        starts = {}
        for droplet_id in droplet_ids:
            pad = self._engine.current_electrode(droplet_id)
            if pad is None:
                raise RuntimeError(f"Cannot locate droplet {droplet_id}")
            starts[droplet_id] = pad
        return starts

    def _return_home(
        self,
        droplet_id: int,
        starts: dict[int, int],
        move_timeout_ms: int,
        on_step: Callable[[str], None] | None,
        reason: str = "",
    ) -> None:
        home = starts[droplet_id]
        self._step(on_step, f"Returning droplet {droplet_id} to E{home}{reason}...")
        self._engine.move_droplets({droplet_id: home}, move_timeout_ms)
        self._check_abort()

    def _closest_pairs(self, droplet_ids: list[int], starts: dict[int, int]) -> list[tuple[int, int]]:
        remaining = list(droplet_ids)
        pairs = []
        while remaining:
            droplet_a, droplet_b = min(
                ((a, b) for i, a in enumerate(remaining) for b in remaining[i + 1 :]),
                key=lambda ab: self._engine.pad_distance(starts[ab[0]], starts[ab[1]]),
            )
            pairs.append((droplet_a, droplet_b))
            remaining.remove(droplet_a)
            remaining.remove(droplet_b)
        return pairs

    def _merge(self, group: list[int], move_timeout_ms: int) -> int:
        pad = self._engine.choose_merge_pad(group, self._sensing_electrode_id, self._reservoirs)
        self._engine.move_droplets({d: pad for d in group}, move_timeout_ms)
        self._check_abort()
        merged = self._engine.confirm_merge(group, pad, move_timeout_ms)
        self._check_abort()
        return merged

    def _sense(
        self,
        droplet_id: int,
        move_timeout_ms: int,
        on_step: Callable[[str], None] | None,
    ) -> float | None:
        self._step(on_step, "Moving to the sensing pad...")
        self._engine.move_droplets({droplet_id: self._sensing_electrode_id}, move_timeout_ms)
        self._check_abort()

        self._step(on_step, "Waiting for the droplet to settle on the sensing pad...")
        deadline = time.monotonic() + SENSING_SETTLE_DELAY_S
        while time.monotonic() < deadline:
            self._check_abort()
            time.sleep(0.05)

        self._step(on_step, "LED on, reading the sensor...")
        self._serial.set_led(True)
        lux = self._serial.read_lux()
        self._serial.set_led(False)
        return lux
