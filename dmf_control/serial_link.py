from __future__ import annotations

import serial


class SerialLink:
    def __init__(self, port: str, baudrate: int = 115200, timeout: float = 1.0) -> None:
        self._ser = serial.Serial(port, baudrate=baudrate, timeout=timeout)

    def close(self) -> None:
        self._ser.close()

    def send_electrodes(self, codes: list[int]) -> None:
        payload = ",".join(str(c) for c in codes)
        self._ser.write(f"E:{payload}\n".encode("ascii"))
        self._ser.flush()

    def run_sequence(self, codes: list[int]) -> None:
        payload = ",".join(str(c) for c in codes)
        self._ser.write(f"SEQ:{payload}\n".encode("ascii"))
        self._ser.flush()

    def run_multi_sequence(self, paths: list[list[int]]) -> None:
        payload = ";".join(",".join(str(c) for c in path) for path in paths)
        self._ser.write(f"SEQM:{payload}\n".encode("ascii"))
        self._ser.flush()

    def all_off(self) -> None:
        self.send_electrodes([0])

    def set_led(self, on: bool) -> None:
        self._ser.write(f"L:{1 if on else 0}\n".encode("ascii"))
        self._ser.flush()

    def read_lux(self, max_skip: int = 5) -> float | None:
        self._ser.reset_input_buffer()
        for _ in range(max_skip + 1):
            raw = self._ser.readline()
            if not raw:
                return None
            line = raw.decode("ascii", errors="ignore").strip()
            if line.startswith("LDR:"):
                try:
                    return float(line[4:])
                except ValueError:
                    return None
        return None
