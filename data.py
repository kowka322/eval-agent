import json
import os

RUNS_DIR = os.path.join("..", "llm-prompt-evaluator", "runs")


def _load(run_id: str) -> dict:
    path = os.path.join(RUNS_DIR, f"{run_id}.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"run '{run_id}' not found in {RUNS_DIR}")
    with open(path) as f:
        return json.load(f)


def list_runs() -> list[dict]:
    if not os.path.isdir(RUNS_DIR):
        return []
    runs = []
    for name in sorted(os.listdir(RUNS_DIR)):
        if not name.endswith(".json"):
            continue
        data = _load(name[:-5])
        runs.append({
            "run_id": data["run_id"],
            "timestamp": data["timestamp"],
            "model": data["model"],
            "n_repeats": data["n_repeats"],
            "n_cases": data["n_cases"],
            "prompts": list(data["results"].keys()),
        })
    return runs


def get_run_summary(run_id: str) -> dict:
    data = _load(run_id)
    return {
        "run_id": data["run_id"],
        "timestamp": data["timestamp"],
        "n_repeats": data["n_repeats"],
        "n_cases": data["n_cases"],
        "prompts": {
            name: {
                "accuracy": round(scores["accuracy"], 3),
                "consistency": round(scores["consistency"], 3),
            }
            for name, scores in data["results"].items()
        },
    }


def get_failing_cases(run_id: str, prompt: str) -> list[dict]:
    data = _load(run_id)
    if prompt not in data["results"]:
        raise KeyError(f"prompt '{prompt}' not in run '{run_id}'. "
                       f"available: {list(data['results'].keys())}")
    return [
        {
            "text": case["text"],
            "expected": case["expected"],
            "accuracy": round(case["accuracy"], 3),
            "consistency": round(case["consistency"], 3),
        }
        for case in data["results"][prompt]["cases"]
        if case["accuracy"] < 1.0
    ]


def compare_runs(run_id_a: str, run_id_b: str) -> dict:
    a = _load(run_id_a)
    b = _load(run_id_b)
    shared = set(a["results"]) & set(b["results"])
    deltas = {}
    for name in sorted(shared):
        deltas[name] = {
            "accuracy_a": round(a["results"][name]["accuracy"], 3),
            "accuracy_b": round(b["results"][name]["accuracy"], 3),
            "accuracy_delta": round(
                b["results"][name]["accuracy"] - a["results"][name]["accuracy"], 3),
            "consistency_a": round(a["results"][name]["consistency"], 3),
            "consistency_b": round(b["results"][name]["consistency"], 3),
            "consistency_delta": round(
                b["results"][name]["consistency"] - a["results"][name]["consistency"], 3),
        }
    return {
        "run_a": {"run_id": a["run_id"], "n_repeats": a["n_repeats"]},
        "run_b": {"run_id": b["run_id"], "n_repeats": b["n_repeats"]},
        "prompts": deltas,
    }