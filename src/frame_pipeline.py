"""Background threads: camera capture and AI inference, so the window and the keys stay live.

Before, one loop did read -> inference (~0.3-0.7 s) -> draw -> keys, so the picture froze
and keys (including X = E-STOP) waited up to one inference. Now:

    camera thread   : reads continuously, keeps ONLY the newest frame (no stale buffer)
    inference thread: takes the newest frame, runs the heavy, stateless part
                      (model + NMS + centroids + exclusion), publishes the result together
                      with the frame it belongs to
    main thread     : shows the newest camera frame with the newest result, reads keys,
                      and runs everything stateful (tracker, pick manager, serial link)

The tracker and the robot logic stay single-threaded (main thread only), so no locks are
needed around them; robot coordinates still come only from analysed frames. OpenCV and
PyTorch release the GIL while working, so the threads really run in parallel.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Callable


@dataclass(frozen=True)
class FramePacket:
    seq: int              # increases by 1 per captured frame
    frame: Any            # BGR image, never modified after publishing
    time: float           # perf_counter() at capture


@dataclass(frozen=True)
class InferenceResult:
    seq: int              # increases by 1 per finished inference
    packet: FramePacket   # the frame that was analysed
    value: Any            # whatever process_fn returned (e.g. detections)
    started: float
    finished: float

    @property
    def inference_ms(self) -> float:
        return (self.finished - self.started) * 1000.0


class LatestFrameGrabber:
    """Reads ``read_fn()`` -> (ok, frame) in a thread; only the newest frame is kept."""

    def __init__(self, read_fn: Callable[[], tuple[bool, Any]], max_failures: int = 30,
                 name: str = "camera") -> None:
        self._read = read_fn
        self._max_failures = max_failures
        self._cond = threading.Condition()
        self._packet: FramePacket | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self.error: str | None = None
        self.fps = 0.0

    def start(self) -> "LatestFrameGrabber":
        self._thread.start()
        return self

    def _run(self) -> None:
        failures, seq, last = 0, 0, None
        while not self._stop.is_set():
            try:
                ok, frame = self._read()
            except Exception as exc:  # camera driver errors must not kill the app silently
                ok, frame = False, None
                self.error = f"camera read raised {exc!r}"
            if not ok or frame is None:
                failures += 1
                if failures >= self._max_failures:
                    self.error = self.error or f"camera returned no frame {failures} times in a row"
                    with self._cond:
                        self._cond.notify_all()
                    return
                self._stop.wait(0.01)
                continue
            failures = 0
            now = perf_counter()
            if last is not None and now > last:
                inst = 1.0 / (now - last)
                self.fps = inst if self.fps == 0 else 0.9 * self.fps + 0.1 * inst
            last = now
            seq += 1
            with self._cond:
                self._packet = FramePacket(seq, frame, now)
                self._cond.notify_all()

    def latest(self) -> FramePacket | None:
        with self._cond:
            return self._packet

    def wait_newer(self, seq: int, timeout: float) -> FramePacket | None:
        """Newest frame with seq > ``seq`` (waits up to ``timeout`` s); None on timeout/stop/error."""
        with self._cond:
            self._cond.wait_for(lambda: (self._packet is not None and self._packet.seq > seq)
                                or self._stop.is_set() or self.error is not None, timeout)
            p = self._packet
            return p if p is not None and p.seq > seq else None

    def stop(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=2.0)


class InferenceWorker:
    """Runs ``process_fn(frame)`` on the newest frame, again and again, in a thread.

    Frames that arrive while an inference runs are skipped (only the newest matters).
    """

    def __init__(self, grabber: LatestFrameGrabber, process_fn: Callable[[Any], Any],
                 name: str = "inference") -> None:
        self._grabber = grabber
        self._process = process_fn
        self._lock = threading.Lock()
        self._result: InferenceResult | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self.error: str | None = None

    def start(self) -> "InferenceWorker":
        self._thread.start()
        return self

    def _run(self) -> None:
        last_frame, seq = 0, 0
        while not self._stop.is_set():
            packet = self._grabber.wait_newer(last_frame, timeout=0.2)
            if packet is None:
                if self._grabber.error is not None:
                    return
                continue
            last_frame = packet.seq
            started = perf_counter()
            try:
                value = self._process(packet.frame)
            except Exception as exc:
                self.error = f"inference failed: {exc!r}"
                return
            seq += 1
            with self._lock:
                self._result = InferenceResult(seq, packet, value, started, perf_counter())

    def latest(self) -> InferenceResult | None:
        with self._lock:
            return self._result

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=5.0)
