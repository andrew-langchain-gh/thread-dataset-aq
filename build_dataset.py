"""Materialize the demo threads into a LangSmith dataset of multi-turn examples.

Each example stores the full reconstructed message list in `inputs.messages`
so downstream experiments can either replay the conversation as-is or
regenerate the final assistant turn.
"""
from __future__ import annotations

from typing import Any

from config import DATASET_NAME, PROJECT_NAME, ls_client
from fetch_threads import list_demo_threads, reconstruct_conversation


def _example_from_thread(thread: Any) -> dict[str, Any] | None:
    thread_id = thread["thread_id"]
    messages = reconstruct_conversation(thread_id)
    if not messages:
        return None

    user_turns = sum(1 for m in messages if m.get("role") == "user")
    final_assistant = next(
        (m["content"] for m in reversed(messages) if m.get("role") == "assistant"),
        "",
    )
    label = (thread["runs"][0].extra or {}).get("metadata", {}).get("demo_label", "")
    return {
        "inputs": {"messages": messages},
        "outputs": {
            "final_assistant": final_assistant,
            "num_user_turns": user_turns,
        },
        "metadata": {
            "thread_id": thread_id,
            "source_project": PROJECT_NAME,
            "demo_label": label,
        },
    }


def _ensure_dataset() -> Any:
    client = ls_client()
    existing = list(client.list_datasets(dataset_name=DATASET_NAME))
    if existing:
        print(f"  reusing existing dataset: {DATASET_NAME}")
        return existing[0]
    dataset = client.create_dataset(
        dataset_name=DATASET_NAME,
        description="Multi-turn threads captured from the thread-dataset-aq demo.",
    )
    print(f"  created dataset: {DATASET_NAME} (id={dataset.id})")
    return dataset


def build_dataset() -> None:
    threads = list_demo_threads()
    if not threads:
        print("No threads found. Run `seed` first.")
        return

    print("Ensuring dataset...")
    dataset = _ensure_dataset()

    examples = [ex for thread in threads if (ex := _example_from_thread(thread))]
    if not examples:
        print("No reconstructible threads.")
        return

    ls_client().create_examples(dataset_id=dataset.id, examples=examples)
    print(f"\nAdded {len(examples)} examples to '{DATASET_NAME}'.")


if __name__ == "__main__":
    build_dataset()
