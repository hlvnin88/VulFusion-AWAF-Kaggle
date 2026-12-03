
import json
import time


PREFIX = "[FCRM_PROGRESS]"


def emit(event, **fields):

    message = {
        "event": event,
        "timestamp": time.time(),
        **fields
    }

    print(
        PREFIX + json.dumps(message),
        flush=True
    )


class ProgressTracker:

    def __init__(self, phase, total):

        self.phase = phase
        self.total = max(int(total), 1)
        self.started = time.monotonic()

        emit(
            "phase_start",
            phase=self.phase,
            total=self.total
        )

    def update(self, completed, **metrics):

        elapsed = time.monotonic() - self.started

        completed = min(
            max(int(completed), 0),
            self.total
        )

        speed = (
            completed / elapsed
            if elapsed > 0
            else 0
        )

        remaining = (
            (self.total - completed) / speed
            if speed > 0
            else None
        )

        emit(
            "phase_progress",
            phase=self.phase,
            completed=completed,
            total=self.total,
            percentage=100 * completed / self.total,
            elapsed=elapsed,
            speed=speed,
            eta=remaining,
            **metrics
        )

    def finish(self):

        emit(
            "phase_end",
            phase=self.phase,
            elapsed=time.monotonic() - self.started,
            percentage=100,
            eta=0
        )
