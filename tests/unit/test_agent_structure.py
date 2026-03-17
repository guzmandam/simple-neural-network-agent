from __future__ import annotations

from google.adk.agents import LoopAgent
from google.adk.agents import SequentialAgent

from nn_factory.agent import app
from nn_factory.agent import root_agent


def test_root_agent_is_sequential_workflow() -> None:
    assert isinstance(root_agent, SequentialAgent)
    assert [agent.name for agent in root_agent.sub_agents] == [
        "intake_agent",
        "analyst_agent",
        "architect_agent",
        "optimization_loop",
    ]


def test_optimization_loop_contains_worker_sequence() -> None:
    optimization_loop = root_agent.sub_agents[-1]

    assert isinstance(optimization_loop, LoopAgent)
    assert [agent.name for agent in optimization_loop.sub_agents] == [
        "engineer_agent",
        "evaluator_agent",
        "refiner_agent",
        "stop_checker",
    ]
    assert app.root_agent.name == root_agent.name
