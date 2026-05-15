"""List and read threads back from LangSmith using the Python SDK.

The README documents the equivalent LangSmith CLI commands side-by-side:
    langsmith thread list --project thread-dataset-aq --format pretty
    langsmith thread get <thread-id> --project thread-dataset-aq --full
"""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from config import PROJECT_NAME, ls_client


def list_demo_threads(hours: int = 24) -> list[Any]:
    """Return threads from the demo project within the last `hours`.

    Each item is a `ListThreadsItem` (TypedDict) with `thread_id`, `runs`,
    `count`, `min_start_time`, `max_start_time`.
    """
    start = datetime.now(UTC) - timedelta(hours=hours)
    return list(
        ls_client().list_threads(project_name=PROJECT_NAME, start_time=start)
    )


def reconstruct_conversation(thread_id: str) -> list[dict[str, str]]:
    """Walk a single thread's root runs and reconstruct the full message list.

    We rely on each chatbot turn writing the cumulative messages list to its
    outputs (see `seed_threads.chatbot_turn`). The newest run therefore carries
    the complete conversation.
    """
    runs = list(
        ls_client().read_thread(
            thread_id=thread_id,
            project_name=PROJECT_NAME,
            order="asc",
        )
    )
    if not runs:
        return []
    final = runs[-1]
    outputs = final.outputs or {}
    messages = outputs.get("messages")
    if isinstance(messages, list):
        return messages
    inputs = final.inputs or {}
    return inputs.get("messages", [])


def print_thread_summary() -> None:
    threads = list_demo_threads()
    print(f"Found {len(threads)} threads in project '{PROJECT_NAME}':\n")
    for thread in threads:
        label = (thread["runs"][0].extra or {}).get("metadata", {}).get("demo_label", "")
        suffix = f" [{label}]" if label else ""
        print(
            f"  thread_id={thread['thread_id']}{suffix}  "
            f"runs={thread['count']}  last_active={thread['max_start_time']}"
        )

    if not threads:
        return

    sample_id = threads[0]["thread_id"]
    print(f"\nReconstructing thread {sample_id}:\n")
    for msg in reconstruct_conversation(sample_id):
        role = msg.get("role", "?")
        content = (msg.get("content") or "").strip().replace("\n", " ")
        print(f"  {role:>9}: {content[:200]}")


if __name__ == "__main__":
    print_thread_summary()
