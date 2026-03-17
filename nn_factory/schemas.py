from __future__ import annotations

from typing import Literal

from pydantic import BaseModel
from pydantic import Field


TaskType = Literal["classification", "regression"]
DatasetFormat = Literal["csv", "npy", "npz"]
TrainingStatus = Literal["success", "error"]


class StateKeys:
    DATASET_PATH = "dataset_path"
    TARGET_ACCURACY = "target_accuracy"
    MAX_ITERATIONS = "max_iterations"
    TASK_TYPE = "task_type"
    DATA_PROFILE = "data_profile"
    CURRENT_BLUEPRINT = "current_blueprint"
    ITERATION_COUNT = "iteration_count"
    BEST_ACCURACY = "best_accuracy"
    LATEST_METRICS = "latest_metrics"
    LATEST_ERROR = "latest_error"
    REFINEMENT_FEEDBACK = "refinement_feedback"
    GOAL_MET = "goal_met"
    EVALUATION_RESULT = "evaluation_result"
    TRAIN_SCRIPT_PATH = "train_script_path"
    RUNTIME_DIR = "runtime_dir"


class DatasetRequest(BaseModel):
    dataset_path: str
    target_accuracy: float = Field(ge=0.0, le=1.0)
    max_iterations: int = Field(ge=1, le=20)


class DataProfile(BaseModel):
    dataset_path: str
    dataset_format: DatasetFormat
    task_type: TaskType
    row_count: int = Field(ge=1)
    feature_count: int = Field(ge=1)
    target_name: str
    target_column_index: int | None = None
    has_header: bool
    missing_value_count: int = Field(ge=0)
    numeric_feature_indices: list[int] = Field(default_factory=list)
    categorical_feature_indices: list[int] = Field(default_factory=list)
    preprocessing_needs: list[str] = Field(default_factory=list)
    num_classes: int | None = Field(default=None, ge=2)
    class_distribution: dict[str, int] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)


class DenseLayerSpec(BaseModel):
    units: int = Field(ge=1)
    activation: Literal["relu", "gelu", "tanh"] = "relu"
    dropout: float = Field(ge=0.0, le=0.9, default=0.0)


class ModelBlueprint(BaseModel):
    framework: Literal["pytorch"] = "pytorch"
    task_type: TaskType
    input_dim: int = Field(ge=1)
    output_dim: int = Field(ge=1)
    hidden_layers: list[DenseLayerSpec] = Field(default_factory=list)
    batch_size: int = Field(ge=1)
    epochs: int = Field(ge=1)
    learning_rate: float = Field(gt=0.0)
    optimizer: Literal["Adam"] = "Adam"
    loss_function: str
    train_validation_split: float = Field(gt=0.0, lt=1.0)
    target_metric: str
    notes: list[str] = Field(default_factory=list)


class TrainingMetrics(BaseModel):
    status: TrainingStatus
    task_type: TaskType
    train_loss: float | None = None
    val_loss: float | None = None
    train_accuracy: float | None = None
    val_accuracy: float | None = None
    best_epoch: int | None = None
    epochs_completed: int = Field(ge=0)
    runtime_seconds: float | None = Field(default=None, ge=0.0)
    error_message: str | None = None


class EvaluationResult(BaseModel):
    success: bool
    exit_code: int
    stdout: str = ""
    stderr: str = ""
    traceback: str | None = None
    script_path: str | None = None
    metrics: TrainingMetrics | None = None


class RefinementDecision(BaseModel):
    goal_met: bool
    diagnosis: str
    action_codes: list[str] = Field(default_factory=list)
    instructions: list[str] = Field(default_factory=list)
    next_step_summary: str
