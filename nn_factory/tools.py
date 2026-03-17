from __future__ import annotations

import csv
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
from google.adk.tools import ToolContext

from .schemas import DataProfile
from .schemas import DatasetRequest
from .schemas import DenseLayerSpec
from .schemas import EvaluationResult
from .schemas import ModelBlueprint
from .schemas import RefinementDecision
from .schemas import StateKeys
from .schemas import TaskType
from .schemas import TrainingMetrics

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUNTIME_DIR = PROJECT_ROOT / "runtime"
PROFILE_PATH = RUNTIME_DIR / "data_profile.json"
BLUEPRINT_PATH = RUNTIME_DIR / "blueprint.json"
METRICS_PATH = RUNTIME_DIR / "metrics.json"
TRAIN_SCRIPT_PATH = RUNTIME_DIR / "train.py"


def build_initial_state(request: DatasetRequest) -> dict[str, Any]:
    return {
        StateKeys.DATASET_PATH: str(Path(request.dataset_path).expanduser().resolve()),
        StateKeys.TARGET_ACCURACY: request.target_accuracy,
        StateKeys.MAX_ITERATIONS: request.max_iterations,
        StateKeys.TASK_TYPE: None,
        StateKeys.DATA_PROFILE: None,
        StateKeys.CURRENT_BLUEPRINT: None,
        StateKeys.ITERATION_COUNT: 0,
        StateKeys.BEST_ACCURACY: 0.0,
        StateKeys.LATEST_METRICS: None,
        StateKeys.LATEST_ERROR: "",
        StateKeys.GOAL_MET: False,
        StateKeys.EVALUATION_RESULT: None,
        StateKeys.TRAIN_SCRIPT_PATH: str(TRAIN_SCRIPT_PATH),
        StateKeys.RUNTIME_DIR: str(RUNTIME_DIR),
        StateKeys.REFINEMENT_FEEDBACK: None,
    }


def ensure_runtime_dir() -> None:
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def is_missing(value: str) -> bool:
    return value is None or not str(value).strip()


def can_cast_float(value: Any) -> bool:
    try:
        float(value)
    except (TypeError, ValueError):
        return False
    return True


def infer_task_type(target_values: list[Any]) -> tuple[TaskType, int | None, dict[str, int]]:
    cleaned = [value for value in target_values if not is_missing(value)]
    unique_values = {str(value) for value in cleaned}

    if not cleaned:
        return "classification", None, {}

    if all(can_cast_float(value) for value in cleaned):
        numeric_values = [float(value) for value in cleaned]
        all_integral = all(float(value).is_integer() for value in numeric_values)
        unique_count = len(set(numeric_values))
        threshold = max(20, int(len(numeric_values) * 0.2))
        if all_integral and unique_count <= threshold:
            distribution = {
                label: sum(1 for value in numeric_values if int(value) == int(float(label)))
                for label in sorted({str(int(value)) for value in numeric_values})
            }
            return "classification", len(distribution), distribution
        return "regression", None, {}

    distribution = {
        label: sum(1 for value in cleaned if str(value) == label)
        for label in sorted(unique_values)
    }
    return "classification", len(distribution), distribution


def choose_csv_target_index(header: list[str] | None, data_rows: list[list[str]]) -> int:
    if not data_rows:
        raise ValueError("Cannot infer target column without data rows.")

    width = len(data_rows[0])
    if header:
        lowered = [value.strip().lower() for value in header]
        for preferred in ("label", "labels", "target", "class", "y"):
            if preferred in lowered:
                return lowered.index(preferred)

    candidate_indices = [0, width - 1] if width > 1 else [0]
    if len(candidate_indices) == 1:
        return candidate_indices[0]

    candidate_details: list[tuple[int, TaskType, int]] = []
    for index in candidate_indices:
        values = [row[index] for row in data_rows]
        task_type, _, _ = infer_task_type(values)
        unique_count = len({str(value) for value in values if not is_missing(value)})
        candidate_details.append((index, task_type, unique_count))

    first, last = candidate_details
    if first[1] == "classification" and last[1] != "classification":
        return first[0]
    if last[1] == "classification" and first[1] != "classification":
        return last[0]
    if first[2] != last[2]:
        return first[0] if first[2] < last[2] else last[0]
    return last[0]


def inspect_csv_dataset(path: Path) -> DataProfile:
    sample = path.read_text(encoding="utf-8", errors="ignore")[:2048]
    has_header = csv.Sniffer().has_header(sample) if sample.strip() else False

    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))

    if not rows:
        raise ValueError(f"Dataset {path} is empty.")

    header = rows[0] if has_header else None
    data_rows = rows[1:] if has_header else rows
    if not data_rows:
        raise ValueError(f"Dataset {path} does not contain any data rows.")

    width = len(data_rows[0])
    if width < 2:
        raise ValueError("Tabular datasets must contain at least one feature column and one target column.")

    for row in data_rows:
        if len(row) != width:
            raise ValueError("CSV dataset rows must all have the same number of columns.")

    target_index = choose_csv_target_index(header, data_rows)
    feature_indices = [index for index in range(width) if index != target_index]
    feature_count = len(feature_indices)
    target_values = [row[target_index] for row in data_rows]
    task_type, num_classes, class_distribution = infer_task_type(target_values)

    missing_value_count = sum(1 for row in data_rows for value in row if is_missing(value))
    numeric_feature_indices: list[int] = []
    categorical_feature_indices: list[int] = []
    for projected_index, source_index in enumerate(feature_indices):
        column = [row[source_index] for row in data_rows if not is_missing(row[source_index])]
        if column and all(can_cast_float(value) for value in column):
            numeric_feature_indices.append(projected_index)
        else:
            categorical_feature_indices.append(projected_index)

    preprocessing_needs: list[str] = []
    if missing_value_count:
        preprocessing_needs.append("impute_missing_values")
    if numeric_feature_indices:
        preprocessing_needs.append("standardize_numeric_features")
    if categorical_feature_indices:
        preprocessing_needs.append("encode_categorical_features")
    if task_type == "classification" and class_distribution:
        largest = max(class_distribution.values())
        smallest = min(class_distribution.values())
        if smallest and largest / smallest >= 2:
            preprocessing_needs.append("handle_class_imbalance")

    target_name = header[target_index] if header else f"column_{target_index}"
    notes = [
        f"Inferred column {target_index} as the supervised target.",
        "Milestone 1 is optimized for tabular datasets.",
    ]

    return DataProfile(
        dataset_path=str(path),
        dataset_format="csv",
        task_type=task_type,
        row_count=len(data_rows),
        feature_count=feature_count,
        target_name=target_name,
        target_column_index=target_index,
        has_header=has_header,
        missing_value_count=missing_value_count,
        numeric_feature_indices=numeric_feature_indices,
        categorical_feature_indices=categorical_feature_indices,
        preprocessing_needs=preprocessing_needs,
        num_classes=num_classes,
        class_distribution=class_distribution,
        notes=notes,
    )


def inspect_numpy_dataset(path: Path) -> DataProfile:
    if path.suffix == ".npy":
        array = np.load(path, allow_pickle=False)
        if array.ndim != 2 or array.shape[1] < 2:
            raise ValueError(".npy datasets must be a 2D array with features plus target in the last column.")
        features = array[:, :-1]
        targets = array[:, -1]
        dataset_format = "npy"
    else:
        archive = np.load(path, allow_pickle=False)
        keys = set(archive.files)
        feature_key = next((key for key in ("X", "x", "features", "data") if key in keys), None)
        target_key = next((key for key in ("y", "Y", "target", "targets", "labels") if key in keys), None)
        if feature_key and target_key:
            features = archive[feature_key]
            targets = archive[target_key]
        elif len(keys) == 1:
            array = archive[next(iter(keys))]
            if array.ndim != 2 or array.shape[1] < 2:
                raise ValueError(".npz datasets must contain either X/y arrays or a single 2D table.")
            features = array[:, :-1]
            targets = array[:, -1]
        else:
            raise ValueError(".npz datasets must expose X/y style arrays or a single 2D array.")
        dataset_format = "npz"

    if features.ndim != 2:
        raise ValueError("Feature matrix must be 2-dimensional.")

    task_type, num_classes, class_distribution = infer_task_type(targets.tolist())
    missing_value_count = int(np.isnan(features).sum()) if np.issubdtype(features.dtype, np.number) else 0
    preprocessing_needs = ["standardize_numeric_features"]
    if missing_value_count:
        preprocessing_needs.append("impute_missing_values")
    if task_type == "classification" and class_distribution:
        largest = max(class_distribution.values())
        smallest = min(class_distribution.values())
        if smallest and largest / smallest >= 2:
            preprocessing_needs.append("handle_class_imbalance")

    return DataProfile(
        dataset_path=str(path),
        dataset_format=dataset_format,
        task_type=task_type,
        row_count=int(features.shape[0]),
        feature_count=int(features.shape[1]),
        target_name="target",
        target_column_index=None,
        has_header=False,
        missing_value_count=missing_value_count,
        numeric_feature_indices=list(range(int(features.shape[1]))),
        categorical_feature_indices=[],
        preprocessing_needs=preprocessing_needs,
        num_classes=num_classes,
        class_distribution=class_distribution,
        notes=["Assumes the last column or explicit y array is the supervised target."],
    )


def inspect_dataset_path(dataset_path: str) -> DataProfile:
    path = Path(dataset_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {path}")

    if path.suffix.lower() == ".csv":
        return inspect_csv_dataset(path)
    if path.suffix.lower() in {".npy", ".npz"}:
        return inspect_numpy_dataset(path)

    raise ValueError("Milestone 1 supports .csv, .npy, and .npz datasets.")


def base_blueprint_for_profile(profile: DataProfile) -> ModelBlueprint:
    width = min(max(profile.feature_count * 4, 64), 256)
    second = min(max(width // 2, 32), 128)
    task_type = profile.task_type

    if task_type == "classification":
        output_dim = max(profile.num_classes or 2, 2)
        loss_function = "CrossEntropyLoss"
        target_metric = "val_accuracy"
    else:
        output_dim = 1
        loss_function = "MSELoss"
        target_metric = "val_loss"

    notes = [
        "Base MLP blueprint generated from the data profile.",
        "Engineer may apply refinement feedback before each new training run.",
    ]
    if "handle_class_imbalance" in profile.preprocessing_needs:
        notes.append("Dataset appears imbalanced; monitor validation accuracy closely.")

    return ModelBlueprint(
        task_type=task_type,
        input_dim=profile.feature_count,
        output_dim=output_dim,
        hidden_layers=[
            {"units": width, "activation": "relu", "dropout": 0.1},
            {"units": second, "activation": "relu", "dropout": 0.1},
        ],
        batch_size=64,
        epochs=10,
        learning_rate=0.001,
        optimizer="Adam",
        loss_function=loss_function,
        train_validation_split=0.2,
        target_metric=target_metric,
        notes=notes,
    )


def apply_refinement_actions(
    blueprint: ModelBlueprint, decision: RefinementDecision | None
) -> ModelBlueprint:
    updated = blueprint.model_copy(deep=True)
    if not decision:
        return updated

    for action in decision.action_codes:
        if action == "increase_capacity":
            for layer in updated.hidden_layers:
                layer.units = min(int(layer.units * 1.5), 512)
            if len(updated.hidden_layers) < 3:
                updated.hidden_layers.append(
                    DenseLayerSpec(
                        units=max(updated.hidden_layers[-1].units // 2, 32),
                        activation="relu",
                        dropout=0.1,
                    )
                )
        elif action == "reduce_capacity":
            for layer in updated.hidden_layers:
                layer.units = max(int(layer.units * 0.7), 16)
        elif action == "add_dropout":
            for layer in updated.hidden_layers:
                layer.dropout = min(round(layer.dropout + 0.1, 2), 0.5)
        elif action == "lower_learning_rate":
            updated.learning_rate = max(updated.learning_rate * 0.5, 1e-5)
        elif action == "raise_epochs":
            updated.epochs = min(updated.epochs + 5, 40)
        elif action == "reduce_epochs":
            updated.epochs = max(updated.epochs - 3, 3)
        elif action == "simplify_architecture":
            updated.hidden_layers = updated.hidden_layers[:1]
            updated.hidden_layers[0].units = max(updated.hidden_layers[0].units // 2, 16)

    if decision.instructions:
        updated.notes = list(dict.fromkeys(updated.notes + decision.instructions))
    return updated


def render_train_script() -> str:
    return """# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "numpy>=2.0.0",
#   "scikit-learn>=1.5.0",
#   "torch>=2.2.0",
# ]
# ///

from __future__ import annotations

import csv
import json
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.data import TensorDataset

RUNTIME_DIR = Path(__file__).resolve().parent
PROFILE_PATH = RUNTIME_DIR / "data_profile.json"
BLUEPRINT_PATH = RUNTIME_DIR / "blueprint.json"
METRICS_PATH = RUNTIME_DIR / "metrics.json"


def load_profile_and_blueprint():
    profile = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
    blueprint = json.loads(BLUEPRINT_PATH.read_text(encoding="utf-8"))
    return profile, blueprint


def load_csv_dataset(path: Path, has_header: bool, target_column_index: int):
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    if has_header:
        rows = rows[1:]
    matrix = np.asarray(rows, dtype=object)
    feature_indices = [index for index in range(matrix.shape[1]) if index != target_column_index]
    X = matrix[:, feature_indices]
    y = matrix[:, target_column_index]
    return X, y


def load_numpy_dataset(path: Path):
    if path.suffix == ".npy":
        array = np.load(path, allow_pickle=False)
        return array[:, :-1], array[:, -1]

    archive = np.load(path, allow_pickle=False)
    keys = set(archive.files)
    feature_key = next((key for key in ("X", "x", "features", "data") if key in keys), None)
    target_key = next((key for key in ("y", "Y", "target", "targets", "labels") if key in keys), None)
    if feature_key and target_key:
        return archive[feature_key], archive[target_key]

    array = archive[next(iter(keys))]
    return array[:, :-1], array[:, -1]


def load_dataset(profile):
    dataset_path = Path(profile["dataset_path"])
    if profile["dataset_format"] == "csv":
        return load_csv_dataset(
            dataset_path,
            profile["has_header"],
            profile["target_column_index"],
        )
    return load_numpy_dataset(dataset_path)


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_layers, output_dim):
        super().__init__()
        layers = []
        current = input_dim
        activation_map = {
            "relu": nn.ReLU,
            "gelu": nn.GELU,
            "tanh": nn.Tanh,
        }
        for spec in hidden_layers:
            layers.append(nn.Linear(current, spec["units"]))
            layers.append(activation_map[spec["activation"]]())
            if spec["dropout"] > 0:
                layers.append(nn.Dropout(spec["dropout"]))
            current = spec["units"]
        layers.append(nn.Linear(current, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, inputs):
        return self.network(inputs)


def main():
    started = time.time()
    profile, blueprint = load_profile_and_blueprint()
    X, y = load_dataset(profile)

    X = np.asarray(X, dtype=np.float32)
    task_type = blueprint["task_type"]

    stratify = None
    if task_type == "classification":
        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(np.asarray(y))
        y_array = y_encoded.astype(np.int64)
        stratify = y_array
    else:
        y_array = np.asarray(y, dtype=np.float32).reshape(-1, 1)

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y_array,
        test_size=blueprint["train_validation_split"],
        random_state=42,
        stratify=stratify,
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)

    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
    if task_type == "classification":
        y_train_tensor = torch.tensor(y_train, dtype=torch.long)
        y_val_tensor = torch.tensor(y_val, dtype=torch.long)
    else:
        y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
        y_val_tensor = torch.tensor(y_val, dtype=torch.float32)

    train_loader = DataLoader(
        TensorDataset(X_train_tensor, y_train_tensor),
        batch_size=blueprint["batch_size"],
        shuffle=True,
    )

    model = MLP(
        input_dim=blueprint["input_dim"],
        hidden_layers=blueprint["hidden_layers"],
        output_dim=blueprint["output_dim"],
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=blueprint["learning_rate"])
    criterion = nn.CrossEntropyLoss() if task_type == "classification" else nn.MSELoss()

    best_val_loss = float("inf")
    best_metrics = None
    epochs_completed = 0

    for epoch in range(1, blueprint["epochs"] + 1):
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_count = 0

        for features, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(features)
            if task_type == "classification":
                loss = criterion(outputs, labels)
                predictions = outputs.argmax(dim=1)
                running_correct += int((predictions == labels).sum().item())
                running_count += int(labels.shape[0])
            else:
                loss = criterion(outputs, labels)
                running_count += int(labels.shape[0])
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * int(labels.shape[0])

        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val_tensor)
            if task_type == "classification":
                val_loss = float(criterion(val_outputs, y_val_tensor).item())
                train_loss = running_loss / max(running_count, 1)
                train_accuracy = running_correct / max(running_count, 1)
                val_predictions = val_outputs.argmax(dim=1)
                val_accuracy = float((val_predictions == y_val_tensor).float().mean().item())
                metrics = {
                    "status": "success",
                    "task_type": task_type,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "train_accuracy": train_accuracy,
                    "val_accuracy": val_accuracy,
                    "best_epoch": epoch,
                    "epochs_completed": epoch,
                    "runtime_seconds": time.time() - started,
                    "error_message": None,
                }
            else:
                val_loss = float(criterion(val_outputs, y_val_tensor).item())
                train_loss = running_loss / max(running_count, 1)
                metrics = {
                    "status": "success",
                    "task_type": task_type,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "train_accuracy": None,
                    "val_accuracy": None,
                    "best_epoch": epoch,
                    "epochs_completed": epoch,
                    "runtime_seconds": time.time() - started,
                    "error_message": None,
                }

        epochs_completed = epoch
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_metrics = metrics

        print(
            f"epoch={epoch} train_loss={metrics['train_loss']:.4f} "
            f"val_loss={metrics['val_loss']:.4f} "
            f"val_accuracy={metrics['val_accuracy'] if metrics['val_accuracy'] is not None else 'n/a'}"
        )

    if best_metrics is None:
        raise RuntimeError("Training did not produce any metrics.")

    best_metrics["epochs_completed"] = epochs_completed
    METRICS_PATH.write_text(json.dumps(best_metrics, indent=2), encoding="utf-8")
    print(f"metrics_saved={METRICS_PATH}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
"""


def summarize_traceback(stdout: str, stderr: str) -> str:
    combined = "\n".join(chunk for chunk in (stdout.strip(), stderr.strip()) if chunk)
    if not combined:
        return "No traceback captured."
    lines = combined.splitlines()
    return "\n".join(lines[-25:])


def evaluate_training_run(result: EvaluationResult, target_accuracy: float) -> RefinementDecision:
    if not result.success:
        return RefinementDecision(
            goal_met=False,
            diagnosis="runtime_error",
            action_codes=["simplify_architecture", "lower_learning_rate"],
            instructions=[
                "Stabilize the generated training script before making the network larger.",
                f"Use the captured traceback to fix the failure: {summarize_traceback(result.stdout, result.stderr)}",
            ],
            next_step_summary="Training failed; simplify the next script iteration and address the traceback.",
        )

    if result.metrics is None:
        return RefinementDecision(
            goal_met=False,
            diagnosis="missing_metrics",
            action_codes=["simplify_architecture"],
            instructions=["Ensure the generated script always writes runtime/metrics.json before exiting."],
            next_step_summary="The run finished without readable metrics, so the next iteration should focus on script robustness.",
        )

    metrics = result.metrics
    if metrics.task_type == "classification" and metrics.val_accuracy is not None:
        if metrics.val_accuracy >= target_accuracy:
            return RefinementDecision(
                goal_met=True,
                diagnosis="target_met",
                action_codes=[],
                instructions=["Validation accuracy reached the requested target."],
                next_step_summary="Target reached; stop the optimization loop.",
            )

        train_accuracy = metrics.train_accuracy or 0.0
        overfit_gap = train_accuracy - (metrics.val_accuracy or 0.0)
        if overfit_gap > 0.08:
            return RefinementDecision(
                goal_met=False,
                diagnosis="overfitting",
                action_codes=["add_dropout", "reduce_capacity"],
                instructions=[
                    "Validation accuracy trails training accuracy materially.",
                    "Regularize the next script with more dropout or less capacity.",
                ],
                next_step_summary="The model is overfitting; regularize the next architecture revision.",
            )

        return RefinementDecision(
            goal_met=False,
            diagnosis="underfitting",
            action_codes=["increase_capacity", "raise_epochs"],
            instructions=[
                "The model is not yet meeting target accuracy.",
                "Increase capacity modestly and train for longer.",
            ],
            next_step_summary="The model is underfitting; increase capacity and training duration.",
        )

    if metrics.task_type == "regression" and metrics.val_loss is not None:
        return RefinementDecision(
            goal_met=False,
            diagnosis="regression_target_requires_custom_metric",
            action_codes=["raise_epochs"],
            instructions=[
                "Regression runs are supported for training, but this milestone stops automatically only on classification accuracy targets.",
                "Continue improving validation loss or extend the stop condition for regression in a follow-up.",
            ],
            next_step_summary="Regression metrics were produced, but the current stop logic is classification-oriented.",
        )

    return RefinementDecision(
        goal_met=False,
        diagnosis="insufficient_metrics",
        action_codes=["simplify_architecture"],
        instructions=["The metrics payload was incomplete; make the next script iteration more defensive."],
        next_step_summary="The metrics payload was incomplete, so the next iteration should improve observability.",
    )


def should_exit_optimization(state: dict[str, Any]) -> bool:
    if bool(state.get(StateKeys.GOAL_MET)):
        return True
    return int(state.get(StateKeys.ITERATION_COUNT, 0)) >= int(state.get(StateKeys.MAX_ITERATIONS, 1))


def store_run_request(
    dataset_path: str,
    target_accuracy: float,
    max_iterations: int,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Store the dataset path and run controls for the current workflow run."""
    request = DatasetRequest(
        dataset_path=dataset_path,
        target_accuracy=target_accuracy,
        max_iterations=max_iterations,
    )
    tool_context.state.update(build_initial_state(request))
    return {"status": "success", "request": request.model_dump()}


def inspect_dataset(tool_context: ToolContext) -> dict[str, Any]:
    """Inspect the dataset in session state and produce a structured data profile."""
    ensure_runtime_dir()
    profile = inspect_dataset_path(tool_context.state[StateKeys.DATASET_PATH])
    tool_context.state[StateKeys.TASK_TYPE] = profile.task_type
    tool_context.state[StateKeys.DATA_PROFILE] = profile.model_dump()
    save_json(PROFILE_PATH, profile.model_dump())
    return {"status": "success", "data_profile": profile.model_dump(), "saved_to": str(PROFILE_PATH)}


def design_blueprint(tool_context: ToolContext) -> dict[str, Any]:
    """Design a tabular neural network blueprint from the existing data profile."""
    ensure_runtime_dir()
    profile = DataProfile.model_validate(tool_context.state[StateKeys.DATA_PROFILE])
    blueprint = base_blueprint_for_profile(profile)
    tool_context.state[StateKeys.CURRENT_BLUEPRINT] = blueprint.model_dump()
    save_json(BLUEPRINT_PATH, blueprint.model_dump())
    return {"status": "success", "blueprint": blueprint.model_dump(), "saved_to": str(BLUEPRINT_PATH)}


def write_training_script(tool_context: ToolContext) -> dict[str, Any]:
    """Write the runtime training script from the current blueprint and refinement feedback."""
    ensure_runtime_dir()
    profile = DataProfile.model_validate(tool_context.state[StateKeys.DATA_PROFILE])
    current_blueprint = ModelBlueprint.model_validate(tool_context.state[StateKeys.CURRENT_BLUEPRINT])
    decision_payload = tool_context.state.get(StateKeys.REFINEMENT_FEEDBACK)
    decision = RefinementDecision.model_validate(decision_payload) if decision_payload else None
    blueprint = apply_refinement_actions(current_blueprint, decision)

    tool_context.state[StateKeys.CURRENT_BLUEPRINT] = blueprint.model_dump()
    tool_context.state[StateKeys.TRAIN_SCRIPT_PATH] = str(TRAIN_SCRIPT_PATH)
    save_json(PROFILE_PATH, profile.model_dump())
    save_json(BLUEPRINT_PATH, blueprint.model_dump())
    TRAIN_SCRIPT_PATH.write_text(render_train_script(), encoding="utf-8")

    return {
        "status": "success",
        "script_path": str(TRAIN_SCRIPT_PATH),
        "blueprint": blueprint.model_dump(),
    }


def run_training_script(tool_context: ToolContext) -> dict[str, Any]:
    """Run the generated training script with uv and capture metrics and errors."""
    ensure_runtime_dir()
    if not TRAIN_SCRIPT_PATH.exists():
        raise FileNotFoundError("runtime/train.py does not exist yet. Run the Engineer first.")

    started = time.time()
    try:
        completed = subprocess.run(
            ["uv", "run", str(TRAIN_SCRIPT_PATH)],
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
            timeout=1200,
        )
        elapsed = time.time() - started
        metrics = None
        if METRICS_PATH.exists():
            metrics = TrainingMetrics.model_validate(load_json(METRICS_PATH))
        result = EvaluationResult(
            success=completed.returncode == 0 and metrics is not None,
            exit_code=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
            traceback=summarize_traceback(completed.stdout, completed.stderr)
            if completed.returncode != 0
            else None,
            script_path=str(TRAIN_SCRIPT_PATH),
            metrics=metrics,
        )
        if result.metrics and result.metrics.runtime_seconds is None:
            result.metrics.runtime_seconds = elapsed
    except subprocess.TimeoutExpired as exc:
        result = EvaluationResult(
            success=False,
            exit_code=124,
            stdout=exc.stdout or "",
            stderr=exc.stderr or "",
            traceback="Training timed out after 1200 seconds.",
            script_path=str(TRAIN_SCRIPT_PATH),
            metrics=None,
        )

    tool_context.state[StateKeys.ITERATION_COUNT] = int(tool_context.state.get(StateKeys.ITERATION_COUNT, 0)) + 1
    tool_context.state[StateKeys.EVALUATION_RESULT] = result.model_dump()
    tool_context.state[StateKeys.LATEST_ERROR] = result.traceback or ""

    if result.metrics:
        tool_context.state[StateKeys.LATEST_METRICS] = result.metrics.model_dump()
        if result.metrics.val_accuracy is not None:
            best_so_far = float(tool_context.state.get(StateKeys.BEST_ACCURACY, 0.0))
            tool_context.state[StateKeys.BEST_ACCURACY] = max(best_so_far, result.metrics.val_accuracy)
    else:
        tool_context.state[StateKeys.LATEST_METRICS] = None

    return {"status": "success", "evaluation_result": result.model_dump()}


def refine_training_plan(tool_context: ToolContext) -> dict[str, Any]:
    """Compare the latest run against the target and emit refinement guidance."""
    evaluation_payload = tool_context.state.get(StateKeys.EVALUATION_RESULT)
    if not evaluation_payload:
        raise ValueError("No evaluation result is available yet.")

    evaluation = EvaluationResult.model_validate(evaluation_payload)
    target_accuracy = float(tool_context.state.get(StateKeys.TARGET_ACCURACY, 0.98))
    decision = evaluate_training_run(evaluation, target_accuracy)
    tool_context.state[StateKeys.REFINEMENT_FEEDBACK] = decision.model_dump()
    tool_context.state[StateKeys.GOAL_MET] = decision.goal_met
    return {"status": "success", "refinement_feedback": decision.model_dump()}
