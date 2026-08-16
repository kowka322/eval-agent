# Eval Agent

A small LangChain agent that answers questions in natural language about
evaluation runs produced by my
[LLM Prompt Evaluator](https://github.com/kowka322/llm-prompt-evaluator).

Built as a learning prototype to work hands-on with tool calling and the
agent loop. Runs fully offline on a local model via Ollama.

## What it does

The harness saves each evaluation run as JSON. This agent reads those files
through four custom tools and decides on its own which ones to call:

| Tool | Purpose |
|---|---|
| `list_runs` | All available runs with metadata |
| `get_run_summary` | Accuracy and consistency per prompt variant |
| `get_failing_cases` | Cases a prompt did not classify perfectly |
| `compare_runs` | Metric deltas between two runs |

Example — "how did definitions do in the second run?" makes the model call
`list_runs` first to find the run id, then `get_run_summary`. No routing
logic is hardcoded; the model chooses based on the tool docstrings.

## Structure

```
data.py            reads run files, plain Python, no LLM
tools.py           @tool wrappers, docstrings written for the model
agent.py           ChatOllama + create_agent + a REPL
01_bind_tools.py   step 1: raw tool calling, inspect tool_calls
02_manual_loop.py  step 2: the agent loop written by hand
```

The two numbered files are not used by the agent. They exist because I
wanted to run the loop manually — bind tools, read `tool_calls`, execute the
function, feed a `ToolMessage` back — before reaching for `create_agent`.

## Requirements

- Python 3.12+
- [Ollama](https://ollama.com) running locally with `qwen3:8b` pulled
- The harness cloned as a sibling directory, with at least one saved run

```bash
pip install -r requirements.txt
python agent.py
```

## Notes and limitations

This is a prototype, not a production agent. No persistent memory, no
recovery from tool failures, no evals on the agent itself.

The agent recovers from tool failures rather than crashing. Asking about a run that does not exist returns the error to the model, which then calls list_runs and reports that the run is missing instead of inventing numbers. I expected the system prompt instruction against fabricating data to be what prevented this, but removing it changed nothing. What mattered was the error message being specific enough to act on.