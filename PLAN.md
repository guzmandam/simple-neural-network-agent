Project Plan: Multi-Agent Neural Network Factory

This document outlines the architectural design for an automated machine learning pipeline using Google Agent Development Kit (ADK) and uv.

1. System Architecture Overview

The system follows a Manager-Worker pattern. A central "Orchestrator" manages the state and hands off tasks to specialized agents. The environment uses uv for ephemeral, reproducible execution.

High-Level Workflow

Manager receives the dataset path.

Analyst Agent performs EDA and saves a data profile.

Architect Agent reads the profile and designs a NN topology.

Engineer Agent generates a train.py script with uv metadata.

Evaluator Agent executes the script and parses metrics.

Refiner Agent (Optimizer) evaluates metrics; if targets aren't met, it sends feedback to the Engineer to begin Step 4 again.

2. Agent Definitions & Prompts

A. The Analyst (EDA Specialist)

Goal: Extract data metadata (input shape, class distribution, normalization requirements).

Tools: PythonCodeInterpreter (with pandas, numpy, scipy).

System Prompt:

You are a Data Analyst Agent. Your task is to inspect a dataset and produce a "Data Profile JSON".

Load the dataset (CSV, NumPy, or Image folders).

Determine the shape of inputs and the nature of the target (Categorical vs. Continuous).

Check for class imbalance.

Suggest preprocessing steps (e.g., MinMax scaling).
Output Format: A JSON object containing input_dim, num_classes, task_type, and preprocessing_needs.

B. The Architect (Model Designer)

Goal: Define the mathematical structure of the network.

Tools: Knowledge Retrieval (Search for SOTA for the specific task).

System Prompt:

You are a Deep Learning Architect. Based on a Data Profile JSON, you must design a Neural Network architecture.

Select the framework (PyTorch is preferred).

Specify layers (CNN for images, MLP for tabular, etc.).

Define initial hyperparameters: Learning Rate, Batch Size, Optimizer, and Loss Function.
Output Format: A technical blueprint JSON describing the layer sequence and hyperparams.

C. The Engineer (The Coder)

Goal: Generate clean, executable, and self-contained Python code.

Tools: FileWriteTool.

System Prompt:

You are a Senior ML Engineer. Your task is to write train.py.

Use the Architect's blueprint.

CRITICAL: Use uv inline dependency metadata at the top of the file (e.g., # /// script \n# dependencies = ["torch", "torchvision"]\n# ///).

Ensure the script saves training metrics (accuracy, loss) to metrics.json upon completion.

Ensure the script handles data loading based on the Analyst's profile.

D. The Evaluator (The Runner)

Goal: Execute the code and validate results.

Tools: ShellExecutor (executing uv run train.py).

System Prompt:

You are an Execution Agent.

Run the command uv run train.py.

Monitor stdout for runtime errors.

If a crash occurs, provide the full traceback to the Engineer.

If successful, read metrics.json and pass the data to the Manager.

E. The Refiner (The Optimizer)

Goal: Compare results against goals and suggest improvements.

Tools: Comparison Logic.

System Prompt:

You are a Performance Optimizer. Compare the results in metrics.json against the target goal (e.g., 98% accuracy).

If the goal is met, terminate the process.

If the goal is not met, analyze why (e.g., "Overfitting" if train_acc >> val_acc).

Formulate specific instructions for the Engineer (e.g., "Add Dropout layers" or "Implement Data Augmentation").

3. Implementation Logic (Google ADK)

Environment Setup

The project structure should be managed by uv:

uv init
uv add google-adk


State Management

Using ADK's SharedContext, we track the following:

dataset_path: Path to input.

data_profile: JSON from Analyst.

current_blueprint: JSON from Architect.

iteration_count: Integer (to prevent infinite loops).

best_accuracy: Float.

The Loop Condition

In the Google ADK Manager, we implement the optimization loop as a SequentialFlow inside a RepeatUntil block:

# Pseudo-logic for the Manager
loop = RepeatUntil(
    condition=lambda context: context.accuracy >= 0.98 or context.iterations > 5,
    task=SequentialFlow([
        engineer_agent,
        evaluator_agent,
        refiner_agent
    ])
)


4. Key Advantages of this Plan

Isolation: By using uv inline metadata, the Engineer agent defines its own environment. If it decides to switch from torch to scikit-learn, it simply updates the metadata header.

Context Efficiency: The Architect doesn't need to see the raw data, only the JSON profile from the Analyst, saving tokens and reducing noise.

Traceback Recovery: If the Evaluator fails, the error message becomes the prompt for the next Engineer iteration, allowing for "Self-Healing" code.