"""The ExperimentTracker over MLflow's local file store (`mlruns/`, git-ignored; Q34).

MLflow 3 keeps the file store in maintenance mode and refuses it unless
MLFLOW_ALLOW_FILE_STORE is true; Q34 fixes the file store, so this adapter opts in for
`file:` URIs only. Nothing is sent over the network."""

import os
from pathlib import Path

from mlflow.entities import Metric, Param, RunTag
from mlflow.tracking import MlflowClient

from countersign_detector.ports import RunRecord


class MlflowTracker:
    def __init__(self, tracking_uri: str) -> None:
        if tracking_uri.startswith("file:"):
            os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
            Path(tracking_uri.removeprefix("file:")).mkdir(parents=True, exist_ok=True)
        self._client = MlflowClient(tracking_uri=tracking_uri)

    def log_run(self, record: RunRecord) -> str:
        experiment = self._client.get_experiment_by_name(record.experiment)
        experiment_id = (
            experiment.experiment_id
            if experiment is not None
            else self._client.create_experiment(record.experiment)
        )
        run = self._client.create_run(experiment_id, run_name=record.run_name)
        run_id: str = run.info.run_id
        try:
            self._client.log_batch(
                run_id,
                metrics=[Metric(k, v, 0, 0) for k, v in record.metrics.items()],
                params=[Param(k, v) for k, v in record.params.items()],
                tags=[RunTag(k, v) for k, v in record.tags.items()],
            )
            for name, content in record.artifacts.items():
                self._client.log_text(run_id, content, name)
        except Exception:
            self._client.set_terminated(run_id, status="FAILED")
            raise
        self._client.set_terminated(run_id)
        return run_id
