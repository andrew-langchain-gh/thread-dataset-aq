# thread-dataset-aq

End-to-end demo of the **LangSmith CLI + Python SDK** for working with multi-turn conversation threads:

1. Generate traced multi-turn threads (`uuid7` thread IDs + `@traceable`).
2. Fetch them back with the SDK *and* the CLI.
3. Push the threads into an **annotation queue** with a rubric for human review.
4. Materialize threads into a **dataset** of multi-turn examples.
5. Run **offline experiments** that score conversations on:
   - `user_satisfaction` — LLM-as-judge
   - `goal_completion` — LLM-as-judge (binary)
   - `conversation_efficiency` — code-based (1 / user_turns)
   - `groundedness` — LLM-as-judge

## Setup

```bash
# 1. Install Python deps (uv manages the venv automatically)
uv sync

# 2. Configure secrets
cp .env.example .env
# Fill in LANGSMITH_API_KEY, OPENAI_API_KEY, and (optionally) LANGSMITH_WORKSPACE_ID.

# 3. Install the LangSmith CLI (optional but recommended)
curl -fsSL https://cli.langsmith.com/install.sh | sh
langsmith auth login
```

The demo project name defaults to `thread-dataset-aq` (override via `LANGSMITH_PROJECT`).

## Quickstart

Run the whole pipeline:

```bash
uv run python main.py all
```

Or run each step individually — recommended the first time so you can inspect what each step produces in the LangSmith UI.

## Step 1 — Seed sample threads (SDK)

```bash
uv run python main.py seed
```

Produces four archetypal threads: a happy path, a frustrated user, a grounded Q&A over a snippet, and a multi-step regex refinement task. The core pattern (see `seed_threads.py`):

```python
from langsmith import traceable, uuid7

@traceable(run_type="chain", name="chatbot_turn")
def chatbot_turn(messages):
    ...
    return {"messages": messages + [reply]}

thread_id = str(uuid7())
chatbot_turn(history, langsmith_extra={"metadata": {"thread_id": thread_id}})
```

Two things to note:

- The `thread_id` lives in the run's `metadata`. LangSmith groups runs by this key into a thread.
- The function's top-level `inputs`/`outputs` both contain a `messages` key. This is the convention LangSmith's multi-turn evaluators and the dataset replay pattern expect.

## Step 2 — Fetch threads (SDK + CLI side-by-side)

### SDK

```bash
uv run python main.py fetch
```

Under the hood (`fetch_threads.py`):

```python
client.list_threads(project_name="thread-dataset-aq", start_time=...)
client.read_thread(thread_id=..., project_name=..., order="asc")
```

### CLI equivalents

```bash
# Same data as list_threads:
langsmith thread list --project thread-dataset-aq --format pretty

# Same data as read_thread, with the full run tree:
langsmith thread get <thread-id> --project thread-dataset-aq --full
```

The CLI defaults to JSON output — perfect for piping to `jq`:

```bash
langsmith thread list --project thread-dataset-aq | jq '.[] | {thread_id, count}'
```

## Step 3 — Annotation queue (SDK)

```bash
uv run python main.py queue
```

`annotation_queue.py` demonstrates the three-layer feedback architecture:

1. **Feedback configs** (org-level schemas) for `thread_quality` (continuous), `thread_outcome` (categorical), and `annotator_notes` (freeform).
2. **Annotation queue** with rubric items referencing those configs and including `score_descriptions` / `value_descriptions` for clarity.
3. **Run assignment** — one run per thread is pushed via `client.add_runs_to_annotation_queue(queue_id, run_ids=[...])`.

The CLI doesn't yet have typed commands for annotation queues, but you can still hit the endpoints with the generic `api` wrapper:

```bash
# List annotation queues
langsmith api annotation-queues

# Inspect a queue's runs
langsmith api "annotation-queues/<queue-id>/runs"
```

## Step 4 — Build the dataset (SDK)

```bash
uv run python main.py dataset
```

`build_dataset.py` reconstructs the full message list for each thread and stores it as one example:

```python
example = {
    "inputs":  {"messages": [...full conversation...]},
    "outputs": {"final_assistant": "...", "num_user_turns": 3},
    "metadata": {"thread_id": "...", "source_project": "thread-dataset-aq", "demo_label": "happy_path"},
}
client.create_examples(dataset_id=dataset.id, examples=[example, ...])
```

### CLI cross-check

```bash
langsmith dataset list --format pretty
langsmith dataset get thread-dataset-aq-threads
langsmith dataset export thread-dataset-aq-threads ./threads.json --limit 100
langsmith example list --dataset thread-dataset-aq-threads --format pretty
```

## Step 5 — Run the experiment (SDK)

```bash
uv run python main.py evaluate            # replay mode (default)
uv run python main.py evaluate --mode regenerate
```

`run_experiment.py` is the core of the demo:

```python
from langsmith import Client
client = Client()

def target(inputs):
    # replay: just hand the captured conversation to evaluators
    return {"messages": inputs["messages"]}

client.evaluate(
    target,
    data="thread-dataset-aq-threads",
    evaluators=[user_satisfaction, goal_completion, conversation_efficiency, groundedness],
    experiment_prefix="thread-quality-replay",
    max_concurrency=4,
    metadata={"models": ["openai:gpt-4o-mini"]},
)
```

In **replay** mode the evaluators score the original captured conversation. In **regenerate** mode the target trims the final assistant turn and asks the model to produce a fresh reply, so the evaluators score *the new candidate response*. Run both, then compare them side-by-side in the LangSmith UI to see how a prompt or model change affects user satisfaction / goal completion / groundedness.

### CLI for experiment results

```bash
langsmith experiment list --dataset thread-dataset-aq-threads --format pretty
langsmith experiment get <experiment-id>
```

## CLI cheat sheet

| Task                          | Command                                                                 |
| ----------------------------- | ----------------------------------------------------------------------- |
| Auth                          | `langsmith auth login`                                                  |
| List projects                 | `langsmith project list`                                                |
| List threads                  | `langsmith thread list --project thread-dataset-aq`                     |
| Inspect one thread            | `langsmith thread get <id> --project thread-dataset-aq --full`          |
| List datasets                 | `langsmith dataset list`                                                |
| Export dataset examples       | `langsmith dataset export thread-dataset-aq-threads ./out.json`         |
| List experiments              | `langsmith experiment list --dataset thread-dataset-aq-threads`         |
| Raw API call (e.g., queues)   | `langsmith api annotation-queues`                                       |

## File map

| File                  | What it shows                                              |
| --------------------- | ---------------------------------------------------------- |
| `config.py`           | Shared `Client`, traced OpenAI client, env loading         |
| `seed_threads.py`     | `@traceable` + `uuid7()` + thread_id metadata              |
| `fetch_threads.py`    | `list_threads` / `read_thread` and message reconstruction  |
| `annotation_queue.py` | `create_feedback_config`, `create_annotation_queue`, `add_runs_to_annotation_queue` |
| `build_dataset.py`    | `create_dataset` + `create_examples` with multi-turn data  |
| `evaluators.py`       | Four conversation-level evaluators (3 LLM-as-judge, 1 code)|
| `run_experiment.py`   | `client.evaluate(...)` with replay vs. regenerate targets  |
| `main.py`             | argparse CLI dispatcher                                    |
