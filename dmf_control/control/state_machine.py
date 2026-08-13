from __future__ import annotations

import threading
import time
from typing import Callable

from dmf_control.comm.serial_link import SerialLink
from dmf_control.sequencer.engine import Engine

SENSING_SETTLE_DELAY_S = 3.0


class StateMachine:
    def __init__(
        self,
        engine: Engine,
        serial: SerialLink,
        sensing_electrode_id: int,
        merge_electrode_id: int,
        abort: threading.Event | None = None,
    ) -> None:
        self._engine = engine
        self._serial = serial
        self._sensing_electrode_id = sensing_electrode_id
        self._merge_electrode_id = merge_electrode_id
        self._abort = abort

    def _check_abort(self) -> None:
        if self._abort is not None and self._abort.is_set():
            raise RuntimeError("Aborted")

    def emergency_reset(self) -> None:
        self._serial.all_off()
        self._serial.set_led(False)

    def move_with_retry(self, droplet_id: int, target_electrode: int, timeout_ms: int, retries: int = 1) -> None:
        for attempt in range(retries + 1):
            try:
                self._engine.move(droplet_id, target_electrode, timeout_ms)
                return
            except (TimeoutError, RuntimeError):
                if attempt == retries:
                    raise
                self._check_abort()
                current = self._engine.current_electrode(droplet_id)
                if current is not None:
                    self._serial.send_electrodes([current])

    def run_merge_and_sense(
        self,
        droplet_a: int,
        droplet_b: int,
        move_timeout_ms: int = 10000,
        on_step: Callable[[str], None] | None = None,
    ) -> float | None:
        def _step(message: str) -> None:
            if on_step is not None:
                on_step(message)

        _step("Merging droplets...")
        self._engine.merge(droplet_a, droplet_b, self._merge_electrode_id, move_timeout_ms)
        self._check_abort()

        _step("Moving to sensing electrode...")
        self.move_with_retry(droplet_a, self._sensing_electrode_id, move_timeout_ms)
        self._check_abort()

        _step("Waiting for droplet to settle at sensing electrode...")
        deadline = time.monotonic() + SENSING_SETTLE_DELAY_S
        while time.monotonic() < deadline:
            self._check_abort()
            time.sleep(0.05)

        _step("Turning on LED and reading sensor...")
        self._serial.set_led(True)
        lux = self._serial.read_lux()
        self._serial.set_led(False)
        return lux
