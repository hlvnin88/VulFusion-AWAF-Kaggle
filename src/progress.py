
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


from contextlib import contextmanager

@contextmanager
def stage(name):
    start=time.monotonic(); emit("stage",name=name)
    yield
    emit("stage_end",name=name,elapsed=time.monotonic()-start)


@contextmanager
def component(name, tensor):
    """Measure one sampled batch on the primary device; never fabricate timings."""
    import os
    if os.environ.get('FCRM_TRACE_BATCH') != '1' or (tensor.is_cuda and tensor.device.index != 0):
        yield
        return
    import torch
    if tensor.is_cuda: torch.cuda.synchronize(tensor.device)
    start=time.monotonic(); emit('component_start',name=name)
    yield
    if tensor.is_cuda: torch.cuda.synchronize(tensor.device)
    emit('component_end',name=name,elapsed=time.monotonic()-start)
