import json
from langchain.tools import tool

import data


@tool
def list_runs() -> str:
    """List all available evaluation runs of the prompt evaluation harness.

    Returns run_id, timestamp, model, number of repeats per case, number of
    test cases, and which prompt variants were evaluated in each run.

    Call this first when the user asks about runs in general, or when you need
    a valid run_id before calling another tool.
    """
    return json.dumps(data.list_runs(), indent=1)


@tool
def get_run_summary(run_id: str) -> str:
    """Get accuracy and consistency for every prompt variant in one run.

    Accuracy is how often the model's answer matched the human label.
    Consistency is how often the model gave the same answer across repeats
    of the same input. They are independent: a prompt can be consistent and
    wrong.

    Args:
        run_id: Identifier of the run, e.g. "2026-08-13_1916". Get valid
            values from list_runs.
    """
    return json.dumps(data.get_run_summary(run_id), indent=1)


@tool
def get_failing_cases(run_id: str, prompt: str) -> str:
    """Get the test cases a given prompt variant did not classify perfectly.

    Returns every case with accuracy below 1.0, including the message text,
    the expected category, and the achieved accuracy and consistency.
    Use this when the user asks where a prompt fails or what kinds of
    messages are hard to classify.

    Args:
        run_id: Identifier of the run, e.g. "2026-08-13_1916".
        prompt: Name of the prompt variant: "bare", "definitions", or
            "examples".
    """
    return json.dumps(data.get_failing_cases(run_id, prompt), indent=1)


@tool
def compare_runs(run_id_a: str, run_id_b: str) -> str:
    """Compare metrics of two runs and report the change for each prompt.

    Returns accuracy and consistency of both runs plus the delta (b minus a)
    for every prompt variant present in both. Use this when the user asks
    whether results changed, improved, or held up between runs.

    Args:
        run_id_a: Identifier of the earlier run.
        run_id_b: Identifier of the later run.
    """
    return json.dumps(data.compare_runs(run_id_a, run_id_b), indent=1)


ALL_TOOLS = [list_runs, get_run_summary, get_failing_cases, compare_runs]