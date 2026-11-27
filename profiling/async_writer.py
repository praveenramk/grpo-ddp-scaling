"""Background writer: all run-log I/O happens off the training thread.

On Explorer every writable path (/courses, /home, /scratch, /projects, and the Slurm logs/ file) is NFS.
There, each open/close/flush of a file costs up to seconds: cal_g12_m8 spent ~9.5 s of every 31.8 s
iteration writing logs. This thread owns the files: each is opened ONCE and kept open, writes are
buffered and flushed every `flush_secs` (and on close), and stdout lines are printed from here too,
so their order is kept. The training thread only enqueues (microseconds).
"""
from __future__ import annotations

import queue
import sys
import threading
import time

_STOP = object()


class AsyncWriter:
    """One daemon thread that owns all run-log files. Writes, callables and console lines run in
    the order they were queued. An error on the writer thread is re-raised by the next drain() or
    close(), so logging failures are not silent."""

    def __init__(self, flush_secs: float = 10.0):
        self.flush_secs = flush_secs
        self._q: queue.Queue = queue.Queue()
        self._files: dict[str, object] = {}
        self._error: BaseException | None = None
        self._closed = False
        self._thread = threading.Thread(target=self._run, name="run-log-writer", daemon=True)
        self._thread.start()

    # ---- called from the training thread ----
    def write(self, path: str, text: str) -> None:
        """Append text to path (opened in append mode on first use, then kept open)."""
        self._q.put(("w", path, text))

    def call(self, fn) -> None:
        """Run fn() on the writer thread (e.g. a TensorBoard record)."""
        self._q.put(("c", fn, None))

    def console(self, line: str) -> None:
        """Print a line to stdout from the writer thread (keeps it ordered with the file writes)."""
        self._q.put(("p", line, None))

    def drain(self) -> None:
        """Block until everything queued so far is written and flushed."""
        if self._closed:
            return
        done = threading.Event()
        self._q.put(("d", done, None))
        done.wait()
        self._raise()

    def close(self) -> None:
        """Flush and close all files, stop the thread, re-raise a writer error (idempotent)."""
        if self._closed:
            return
        self._closed = True
        self._q.put((_STOP, None, None))
        self._thread.join()
        self._raise()

    def _raise(self) -> None:
        if self._error is not None:
            err, self._error = self._error, None
            raise RuntimeError("run-log writer failed") from err

    # ---- writer thread ----
    def _flush_all(self) -> None:
        for f in self._files.values():
            f.flush()
        sys.stdout.flush()

    def _run(self) -> None:
        next_flush = time.monotonic() + self.flush_secs
        while True:
            try:
                item = self._q.get(timeout=max(0.0, next_flush - time.monotonic()))
            except queue.Empty:
                item = None
            try:
                if item is not None:
                    kind, a, b = item
                    if kind is _STOP:
                        try:
                            self._flush_all()
                            for f in self._files.values():
                                f.close()
                        except BaseException as e:
                            self._error = self._error or e
                        self._files.clear()
                        return
                    if kind == "w":
                        f = self._files.get(a)
                        if f is None:
                            f = self._files[a] = open(a, "a", buffering=1 << 20)
                        f.write(b)
                    elif kind == "c":
                        a()
                    elif kind == "p":
                        sys.stdout.write(a + "\n")
                    elif kind == "d":
                        self._flush_all()
                        a.set()
                if time.monotonic() >= next_flush:
                    self._flush_all()
                    next_flush = time.monotonic() + self.flush_secs
            except BaseException as e:      # keep draining so drain()/close() never hang
                if self._error is None:
                    self._error = e
                if item is not None and item[0] == "d":
                    item[1].set()
