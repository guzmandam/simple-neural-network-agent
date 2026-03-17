from __future__ import annotations

import csv
from pathlib import Path

from nn_factory.schemas import DataProfile
from nn_factory.schemas import DatasetRequest
from nn_factory.schemas import EvaluationResult
from nn_factory.schemas import RefinementDecision
from nn_factory.tools import apply_refinement_actions
from nn_factory.tools import base_blueprint_for_profile
from nn_factory.tools import build_initial_state
from nn_factory.tools import evaluate_training_run
from nn_factory.tools import inspect_dataset_path
from nn_factory.tools import render_train_script
from nn_factory.tools import should_exit_optimization
from nn_factory.tools import store_run_request


class DummyToolContext:
    def __init__(self) -> None:
        self.state: dict = {}


def write_csv(path: Path, rows: list[list[object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerows(rows)


def test_inspect_dataset_path_profiles_csv_classification(tmp_path: Path) -> None:
    dataset = tmp_path / "toy.csv"
    write_csv(
        dataset,
        [
            ["feature_a", "feature_b", "label"],
            [0.1, 1.0, "shirt"],
            [0.2, 0.8, "shirt"],
            [0.9, 0.1, "shoe"],
            [0.8, 0.2, "shoe"],
        ],
    )

    profile = inspect_dataset_path(str(dataset))

    assert profile.dataset_format == "csv"
    assert profile.task_type == "classification"
    assert profile.feature_count == 2
    assert profile.num_classes == 2
    assert profile.class_distribution == {"shirt": 2, "shoe": 2}
    assert "standardize_numeric_features" in profile.preprocessing_needs
    assert profile.target_column_index == 2


def test_inspect_dataset_path_infers_label_first_csv_target(tmp_path: Path) -> None:
    dataset = tmp_path / "label_first.csv"
    write_csv(
        dataset,
        [
            ["label", "pixel_0", "pixel_1"],
            [0, 0.0, 1.0],
            [1, 1.0, 0.0],
            [0, 0.2, 0.8],
            [1, 0.8, 0.2],
        ],
    )

    profile = inspect_dataset_path(str(dataset))

    assert profile.target_column_index == 0
    assert profile.target_name == "label"
    assert profile.num_classes == 2


def test_apply_refinement_actions_updates_blueprint() -> None:
    profile = DataProfile(
        dataset_path="/tmp/data.csv",
        dataset_format="csv",
        task_type="classification",
        row_count=10,
        feature_count=4,
        target_name="label",
        target_column_index=4,
        has_header=True,
        missing_value_count=0,
        numeric_feature_indices=[0, 1, 2, 3],
        categorical_feature_indices=[],
        preprocessing_needs=["standardize_numeric_features"],
        num_classes=3,
        class_distribution={"0": 3, "1": 3, "2": 4},
        notes=[],
    )
    blueprint = base_blueprint_for_profile(profile)
    decision = RefinementDecision(
        goal_met=False,
        diagnosis="underfitting",
        action_codes=["increase_capacity", "raise_epochs", "add_dropout"],
        instructions=["Increase representational power."],
        next_step_summary="Try a larger network.",
    )

    updated = apply_refinement_actions(blueprint, decision)

    assert updated.epochs > blueprint.epochs
    assert updated.hidden_layers[0].units > blueprint.hidden_layers[0].units
    assert updated.hidden_layers[0].dropout > blueprint.hidden_layers[0].dropout
    assert "Increase representational power." in updated.notes


def test_render_train_script_contains_uv_metadata() -> None:
    script = render_train_script()

    assert "# /// script" in script
    assert '"torch>=2.2.0"' in script
    assert "METRICS_PATH" in script
    assert "runtime_seconds" in script


def test_evaluate_training_run_marks_goal_met() -> None:
    evaluation = EvaluationResult.model_validate(
        {
            "success": True,
            "exit_code": 0,
            "stdout": "",
            "stderr": "",
            "traceback": None,
            "script_path": "runtime/train.py",
            "metrics": {
                "status": "success",
                "task_type": "classification",
                "train_loss": 0.1,
                "val_loss": 0.2,
                "train_accuracy": 0.95,
                "val_accuracy": 0.93,
                "best_epoch": 4,
                "epochs_completed": 4,
                "runtime_seconds": 1.5,
                "error_message": None,
            },
        }
    )

    decision = evaluate_training_run(evaluation, 0.90)

    assert decision.goal_met is True
    assert decision.diagnosis == "target_met"


def test_should_exit_optimization_checks_goal_and_iteration_cap() -> None:
    assert should_exit_optimization({"goal_met": True, "iteration_count": 1, "max_iterations": 5}) is True
    assert should_exit_optimization({"goal_met": False, "iteration_count": 5, "max_iterations": 5}) is True
    assert should_exit_optimization({"goal_met": False, "iteration_count": 2, "max_iterations": 5}) is False


def test_build_initial_state_resolves_defaults(tmp_path: Path) -> None:
    dataset = tmp_path / "train.csv"
    dataset.write_text("a,b\n1,0\n", encoding="utf-8")

    state = build_initial_state(
        DatasetRequest(dataset_path=str(dataset), target_accuracy=0.9, max_iterations=3)
    )

    assert Path(state["dataset_path"]).is_absolute()
    assert state["target_accuracy"] == 0.9
    assert state["iteration_count"] == 0
    assert state["data_profile"] is None
    assert state["current_blueprint"] is None
    assert state["latest_metrics"] is None


def test_store_run_request_populates_state(tmp_path: Path) -> None:
    dataset = tmp_path / "train.csv"
    dataset.write_text("a,b\n1,0\n", encoding="utf-8")
    tool_context = DummyToolContext()

    result = store_run_request(str(dataset), 0.87, 4, tool_context)

    assert result["status"] == "success"
    assert Path(tool_context.state["dataset_path"]).is_absolute()
    assert tool_context.state["target_accuracy"] == 0.87
    assert tool_context.state["max_iterations"] == 4
    assert tool_context.state["goal_met"] is False
