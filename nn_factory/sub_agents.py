from __future__ import annotations

from typing import AsyncGenerator

from google.adk.agents import Agent
from google.adk.agents import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event
from google.adk.events import EventActions
from google.genai import types

from .prompts import INTAKE_PROMPT
from .prompts import ANALYST_PROMPT
from .prompts import ARCHITECT_PROMPT
from .prompts import ENGINEER_PROMPT
from .prompts import EVALUATOR_PROMPT
from .prompts import REFINER_PROMPT
from .tools import design_blueprint
from .tools import inspect_dataset
from .tools import refine_training_plan
from .tools import run_training_script
from .tools import should_exit_optimization
from .tools import store_run_request
from .tools import write_training_script

MODEL_NAME = "gemini-3-flash-preview"


class StopChecker(BaseAgent):
    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        if should_exit_optimization(ctx.session.state):
            yield Event(author=self.name, actions=EventActions(escalate=True))
            return

        yield Event(
            author=self.name,
            content=types.Content(
                role="model",
                parts=[types.Part(text="Optimization target not met yet; continue the loop.")],
            ),
        )


def create_intake_agent() -> Agent:
    return Agent(
        name="intake_agent",
        model=MODEL_NAME,
        description="Captures dataset path and run controls before the workflow starts.",
        instruction=INTAKE_PROMPT,
        tools=[store_run_request],
        output_key="intake_summary",
    )


def create_analyst_agent() -> Agent:
    return Agent(
        name="analyst_agent",
        model=MODEL_NAME,
        description="Profiles a tabular dataset and writes a reusable data profile.",
        instruction=ANALYST_PROMPT,
        tools=[inspect_dataset],
        output_key="analyst_summary",
    )


def create_architect_agent() -> Agent:
    return Agent(
        name="architect_agent",
        model=MODEL_NAME,
        description="Designs a tabular neural network blueprint from the data profile.",
        instruction=ARCHITECT_PROMPT,
        tools=[design_blueprint],
        output_key="architect_summary",
    )


def create_engineer_agent() -> Agent:
    return Agent(
        name="engineer_agent",
        model=MODEL_NAME,
        description="Writes the generated training script into the runtime directory.",
        instruction=ENGINEER_PROMPT,
        tools=[write_training_script],
        output_key="engineer_summary",
    )


def create_evaluator_agent() -> Agent:
    return Agent(
        name="evaluator_agent",
        model=MODEL_NAME,
        description="Executes the generated training script and captures metrics or tracebacks.",
        instruction=EVALUATOR_PROMPT,
        tools=[run_training_script],
        output_key="evaluator_summary",
    )


def create_refiner_agent() -> Agent:
    return Agent(
        name="refiner_agent",
        model=MODEL_NAME,
        description="Compares metrics to the target and produces refinement guidance.",
        instruction=REFINER_PROMPT,
        tools=[refine_training_plan],
        output_key="refiner_summary",
    )


def create_stop_checker() -> StopChecker:
    return StopChecker(name="stop_checker")
