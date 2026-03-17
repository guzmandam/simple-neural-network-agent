from __future__ import annotations

import argparse
import asyncio
import json

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from nn_factory.agent import app
from nn_factory.tools import build_initial_state
from nn_factory.schemas import DatasetRequest
from nn_factory.schemas import StateKeys


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Google ADK neural network factory against a tabular dataset."
    )
    parser.add_argument("--dataset", required=True, help="Path to a .csv, .npy, or .npz dataset.")
    parser.add_argument(
        "--target-accuracy",
        type=float,
        default=0.98,
        help="Validation accuracy target for the optimization loop.",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=5,
        help="Maximum number of optimization iterations before stopping.",
    )
    parser.add_argument(
        "--user-id",
        default="local_user",
        help="ADK session user id.",
    )
    parser.add_argument(
        "--session-id",
        default=None,
        help="Optional explicit ADK session id.",
    )
    parser.add_argument(
        "--message",
        default=(
            "Run the neural network factory workflow for the dataset in session state. "
            "Complete analysis, architecture design, code generation, execution, and "
            "refinement until the stop condition is met."
        ),
        help="Initial user message for the ADK runner.",
    )
    return parser.parse_args()


def summarize_state(state: dict) -> dict:
    return {
        StateKeys.DATASET_PATH: state.get(StateKeys.DATASET_PATH),
        StateKeys.TASK_TYPE: state.get(StateKeys.TASK_TYPE),
        StateKeys.ITERATION_COUNT: state.get(StateKeys.ITERATION_COUNT),
        StateKeys.BEST_ACCURACY: state.get(StateKeys.BEST_ACCURACY),
        StateKeys.GOAL_MET: state.get(StateKeys.GOAL_MET),
        StateKeys.DATA_PROFILE: state.get(StateKeys.DATA_PROFILE),
        StateKeys.CURRENT_BLUEPRINT: state.get(StateKeys.CURRENT_BLUEPRINT),
        StateKeys.LATEST_METRICS: state.get(StateKeys.LATEST_METRICS),
        StateKeys.LATEST_ERROR: state.get(StateKeys.LATEST_ERROR),
        StateKeys.REFINEMENT_FEEDBACK: state.get(StateKeys.REFINEMENT_FEEDBACK),
    }


async def run() -> None:
    args = parse_args()
    request = DatasetRequest(
        dataset_path=args.dataset,
        target_accuracy=args.target_accuracy,
        max_iterations=args.max_iterations,
    )

    session_service = InMemorySessionService()
    runner = Runner(app=app, session_service=session_service)
    session = await session_service.create_session(
        app_name=app.name,
        user_id=args.user_id,
        session_id=args.session_id,
        state=build_initial_state(request),
    )

    async for event in runner.run_async(
        user_id=session.user_id,
        session_id=session.id,
        new_message=types.Content(role="user", parts=[types.Part(text=args.message)]),
    ):
        if event.content and event.content.parts:
            text = "".join(part.text or "" for part in event.content.parts)
            if text:
                print(f"[{event.author}]: {text}")

    final_session = await session_service.get_session(
        app_name=app.name,
        user_id=session.user_id,
        session_id=session.id,
    )
    print(json.dumps(summarize_state(final_session.state), indent=2, sort_keys=True))


def main() -> None:
    asyncio.run(run())


if __name__ == "__main__":
    main()
