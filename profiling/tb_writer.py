"""Minimal TensorBoard scalar writer: ONE open file, ONE event record per step.

Why not torch.utils.tensorboard.SummaryWriter: without TensorFlow installed, tensorboard's fallback
file layer (compat/tensorflow_stub/io/gfile.py) opens and closes the event file for every single
scalar, synchronously in the training process. With ~90 metrics per step that is ~90 open/close
pairs per step: ~1.6 s per step on a local WSL drive and ~89 s per step on Explorer's network
filesystem (the cal_g12_m4 run: "log 81.9%" of each iteration). This writer produces the same event
file format (readable by `tensorboard --logdir`) with one buffered write + flush per step.
"""
from __future__ import annotations

import os
import socket
import time


class ScalarEventWriter:
    """TensorBoard event file with scalar records only; used from the AsyncWriter thread."""

    def __init__(self, log_dir: str):
        # imported here so the rest of the logger works without tensorboard installed
        from tensorboard.compat.proto.event_pb2 import Event
        from tensorboard.compat.proto.summary_pb2 import Summary
        from tensorboard.summary.writer.record_writer import RecordWriter
        self._Event, self._Summary = Event, Summary
        os.makedirs(log_dir, exist_ok=True)
        name = f"events.out.tfevents.{int(time.time())}.{socket.gethostname()}.{os.getpid()}"
        self.path = os.path.join(log_dir, name)
        self._file = open(self.path, "wb")
        self._writer = RecordWriter(self._file)
        self._write(Event(wall_time=time.time(), file_version="brain.Event:2"))

    def _write(self, event) -> None:
        self._writer.write(event.SerializeToString())
        self._file.flush()        # one flush per record: the file is readable live, at one write per step

    def add_scalars(self, scalars: dict[str, float], step: int) -> None:
        """All scalars of one step in a single event record (tag -> value)."""
        if not scalars:
            return
        values = [self._Summary.Value(tag=tag, simple_value=float(v)) for tag, v in scalars.items()]
        self._write(self._Event(wall_time=time.time(), step=int(step), summary=self._Summary(value=values)))

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None
