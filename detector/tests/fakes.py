"""Fakes for the ports, shared by several test modules."""

from countersign_detector.ports import RunRecord


class MemoryTracker:
    def __init__(self) -> None:
        self.runs: list[RunRecord] = []

    def log_run(self, record: RunRecord) -> str:
        self.runs.append(record)
        return f"run-{len(self.runs)}"


class TrackerDown(Exception):
    pass


class FailingTracker:
    def log_run(self, record: RunRecord) -> str:
        raise TrackerDown
