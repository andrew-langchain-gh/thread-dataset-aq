"""Push the demo threads' final runs into a LangSmith annotation queue.

Demonstrates the three-layer feedback architecture programmatically:
    1. Org-level feedback configs (the schema for each feedback key)
    2. A queue-level rubric pointing at those configs
    3. Adding specific run IDs to the queue for human reviewers
"""
from __future__ import annotations

from typing import Any

from config import QUEUE_NAME, ls_client, workspace_url
from fetch_threads import list_demo_threads


FEEDBACK_CONFIGS: list[dict[str, Any]] = [
    {
        "key": "thread_quality",
        "config": {"type": "continuous", "min": 0, "max": 1},
        "is_lower_score_better": False,
    },
    {
        "key": "thread_outcome",
        "config": {
            "type": "categorical",
            "categories": [
                {"value": 1, "label": "Pass"},
                {"value": 0.5, "label": "Partial"},
                {"value": 0, "label": "Fail"},
            ],
        },
    },
    {
        "key": "annotator_notes",
        "config": {"type": "freeform"},
    },
]


def ensure_feedback_configs() -> None:
    client = ls_client()
    for entry in FEEDBACK_CONFIGS:
        try:
            client.create_feedback_config(
                entry["key"],
                feedback_config=entry["config"],
                **(
                    {"is_lower_score_better": entry["is_lower_score_better"]}
                    if "is_lower_score_better" in entry
                    else {}
                ),
            )
            print(f"  feedback config ready: {entry['key']}")
        except Exception as exc:  # noqa: BLE001 - LangSmith 400 if key already differs
            print(f"  feedback config {entry['key']} skipped: {exc}")


def ensure_queue() -> Any:
    client = ls_client()
    existing = list(client.list_annotation_queues(name=QUEUE_NAME))
    if existing:
        print(f"  reusing existing queue: {QUEUE_NAME}")
        return existing[0]

    queue = client.create_annotation_queue(
        name=QUEUE_NAME,
        description="Review queue for thread-dataset-aq demo threads.",
        rubric_instructions=(
            "Review the full conversation. Score thread_quality (0=poor, 1=excellent), "
            "pick a thread_outcome, and leave any notes that explain edge cases."
        ),
        rubric_items=[
            {
                "feedback_key": "thread_quality",
                "description": "Overall quality of the assistant across the entire thread.",
                "score_descriptions": {
                    "0": "Mostly unhelpful or incorrect",
                    "1": "Accurate, on-task, and well-paced",
                },
                "is_required": True,
            },
            {
                "feedback_key": "thread_outcome",
                "description": "Did the assistant satisfy the user's overall goal?",
                "value_descriptions": {
                    "Pass": "User's goal was clearly satisfied",
                    "Partial": "Some progress, but unresolved or incomplete",
                    "Fail": "User left without their goal met",
                },
                "is_required": True,
            },
            {
                "feedback_key": "annotator_notes",
                "description": "Anything noteworthy about hallucinations, tone, or trajectory.",
                "is_required": False,
            },
        ],
    )
    print(f"  created queue: {QUEUE_NAME} (id={queue.id})")
    return queue


def push_threads_to_queue() -> None:
    threads = list_demo_threads()
    if not threads:
        print("No threads found. Run `seed` first.")
        return

    print("Ensuring feedback configs...")
    ensure_feedback_configs()

    print("Ensuring annotation queue...")
    queue = ensure_queue()

    # One run per thread is enough for review — pick the latest root run, which
    # carries the full conversation in its outputs.
    run_ids = [thread["runs"][-1].id for thread in threads]
    ls_client().add_runs_to_annotation_queue(queue.id, run_ids=run_ids)
    print(f"\nAdded {len(run_ids)} runs to queue '{QUEUE_NAME}'.")
    print(f"Review here: {workspace_url()}/annotation-queues/{queue.id}")


if __name__ == "__main__":
    push_threads_to_queue()
