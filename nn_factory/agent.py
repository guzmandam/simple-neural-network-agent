from __future__ import annotations

from google.adk.agents import LoopAgent
from google.adk.agents import SequentialAgent
from google.adk.apps import App

from .sub_agents import create_intake_agent
from .sub_agents import create_analyst_agent
from .sub_agents import create_architect_agent
from .sub_agents import create_engineer_agent
from .sub_agents import create_evaluator_agent
from .sub_agents import create_refiner_agent
from .sub_agents import create_stop_checker

APP_NAME = "nn_factory"
ABSOLUTE_MAX_ITERATIONS = 12


def create_optimization_loop() -> LoopAgent:
    return LoopAgent(
        name="optimization_loop",
        sub_agents=[
            create_engineer_agent(),
            create_evaluator_agent(),
            create_refiner_agent(),
            create_stop_checker(),
        ],
        max_iterations=ABSOLUTE_MAX_ITERATIONS,
    )


def create_root_agent() -> SequentialAgent:
    return SequentialAgent(
        name="nn_factory_root",
        sub_agents=[
            create_intake_agent(),
            create_analyst_agent(),
            create_architect_agent(),
            create_optimization_loop(),
        ],
    )


root_agent = create_root_agent()
app = App(name=APP_NAME, root_agent=root_agent)
