## Neural Network Factory

This project implements `PLAN.md` as a Google ADK multi-agent workflow in Python and uses `uv` for local execution.

### What it does

The workflow is organized as:

- `analyst_agent` profiles a tabular dataset.
- `architect_agent` designs a PyTorch MLP blueprint.
- `engineer_agent` writes `runtime/train.py` with uv inline dependencies.
- `evaluator_agent` runs the script with `uv run`.
- `refiner_agent` compares metrics to the target and guides the next iteration.
- `stop_checker` ends the `LoopAgent` when the goal is met or the iteration cap is reached.

The first milestone is tabular-first and currently supports `.csv`, `.npy`, and `.npz`.

### Project layout

- `nn_factory/agent.py`: root ADK app and workflow composition
- `nn_factory/sub_agents.py`: worker agent factories plus the custom stop checker
- `nn_factory/tools.py`: dataset inspection, blueprint generation, script writing, execution, and refinement helpers
- `nn_factory/schemas.py`: JSON-safe contracts and session-state keys
- `runtime/`: generated `train.py`, `metrics.json`, and JSON snapshots
- `main.py`: local CLI wrapper around the ADK `Runner`

### Architecture

The workflow is composed as a `SequentialAgent` with a nested `LoopAgent` for iterative optimization.

```mermaid
flowchart TD
    Dataset["Dataset\n.csv / .npy / .npz"]
    CLI["CLI\nmain.py"]
    Web["ADK Web\nuv run adk web ."]
    App["ADK App\nnn_factory/agent.py"]
    Intake["intake_agent\nstore_run_request"]
    Analyst["analyst_agent\ninspect_dataset"]
    Architect["architect_agent\ndesign_blueprint"]

    subgraph Loop["optimization_loop (LoopAgent)"]
        Engineer["engineer_agent\nwrite_training_script"]
        Evaluator["evaluator_agent\nrun_training_script"]
        Refiner["refiner_agent\nrefine_training_plan"]
        Stop["stop_checker"]
    end

    Profile["runtime/data_profile.json"]
    Blueprint["runtime/blueprint.json"]
    Script["runtime/train.py"]
    Metrics["runtime/metrics.json"]
    State["Session State\ncurrent blueprint, metrics,\nfeedback, best accuracy"]

    CLI --> App
    Web --> App
    Dataset --> Intake
    App --> Intake --> Analyst --> Architect --> Engineer
    Analyst --> Profile
    Architect --> Blueprint
    Engineer --> Script
    Script --> Evaluator
    Evaluator --> Metrics
    Metrics --> Refiner --> Stop
    Stop -->|continue| Engineer
    Stop -->|goal met or max iterations| State

    Intake --> State
    Analyst --> State
    Architect --> State
    Evaluator --> State
    Refiner --> State
```

### Prerequisites

Set Google model credentials before invoking the ADK workflow.

For AI Studio development:

```bash
export GOOGLE_API_KEY=your_key
export GOOGLE_GENAI_USE_VERTEXAI=false
```

For Vertex AI:

```bash
export GOOGLE_CLOUD_PROJECT=your_project
export GOOGLE_CLOUD_LOCATION=global
export GOOGLE_GENAI_USE_VERTEXAI=true
```

### Install

```bash
uv sync
```

### Run locally

```bash
uv run python main.py --dataset datasets/fashion-mnist_train.csv --target-accuracy 0.90 --max-iterations 3
```

The final state summary is printed at the end of the run. Generated artifacts are written under `runtime/`.

### Run in ADK web

```bash
uv run adk web .
```

The ADK app is exported from `nn_factory/agent.py` as both `root_agent` and `app`.

The workflow now starts with an intake agent, so the first web message can include the run request directly. Example:

```text
Run the neural network factory on datasets/fashion-mnist_train.csv with target_accuracy 0.90 and max_iterations 3.
```

If `target_accuracy` or `max_iterations` are omitted in the web app, the intake agent defaults them to `0.98` and `5`. If `dataset_path` is missing, it will ask a follow-up question before continuing.

### Tests

Run the offline unit tests:

```bash
uv run pytest
```

These tests cover dataset profiling, blueprint refinement, script generation, and loop-stop logic without requiring model access.
