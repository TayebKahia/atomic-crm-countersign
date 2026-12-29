"""Settings from the environment and detector/.env (git-ignored). Relative paths resolve
from the directory the command runs in (detector/)."""

from pathlib import Path
from typing import Literal

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class DetectorSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    openai_api_key: SecretStr | None = None
    detector_data_dir: Path = Path("data")
    mlflow_tracking_uri: str = "file:./mlruns"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    @field_validator("openai_api_key", mode="before")
    @classmethod
    def _empty_key_is_no_key(cls, value: object) -> object:
        return None if value == "" else value

    @property
    def raw_dir(self) -> Path:
        return self.detector_data_dir / "raw"

    @property
    def generated_dir(self) -> Path:
        return self.detector_data_dir / "generated"

    @property
    def test_dir(self) -> Path:
        return self.detector_data_dir / "test"

    @property
    def reports_dir(self) -> Path:
        return self.detector_data_dir / "reports"

    @property
    def pilot_path(self) -> Path:
        return self.generated_dir / "pilot.jsonl"

    @property
    def models_dir(self) -> Path:
        """Trained weights: private, never in git, an image or an upload (Q14)."""
        return self.detector_data_dir / "models"

    @property
    def tries_dir(self) -> Path:
        return self.detector_data_dir / "tries"

    @property
    def training_dir(self) -> Path:
        return self.detector_data_dir / "training"

    @property
    def written_csv(self) -> Path:
        """The 60 notes written for the test set (DECISIONS T04-1), outside git."""
        return self.detector_data_dir / "written" / "written_notes.csv"

    @property
    def audit_dir(self) -> Path:
        """The blind audit sheets, the sample record and the result (T04-2), outside git."""
        return self.detector_data_dir / "audit"
