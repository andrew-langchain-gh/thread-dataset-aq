"""Seed a handful of multi-turn traced conversations into LangSmith.

Each conversation:
- Uses a unique uuid7() thread_id passed via `langsmith_extra` metadata so
  LangSmith groups runs into a thread.
- Top-level inputs/outputs use a `messages` key so the captured threads work
  with multi-turn evaluators downstream.
"""
from __future__ import annotations

from typing import Any

from langsmith import traceable, uuid7

from config import SEED_MODEL, openai_client


SYSTEM_PROMPT = (
    "You are a concise technical assistant. Answer in 1-3 sentences unless the "
    "user explicitly asks for more detail. Use only information present in the "
    "conversation; if you are unsure, say so."
)


@traceable(run_type="chain", name="chatbot_turn")
def chatbot_turn(messages: list[dict[str, str]]) -> dict[str, Any]:
    """Produce the next assistant reply given a conversation history.

    Returning a dict with a `messages` key keeps the full conversation visible
    at the run level, which lets LangSmith's multi-turn evaluators read the
    whole exchange directly.
    """
    full_messages = [{"role": "system", "content": SYSTEM_PROMPT}, *messages]
    completion = openai_client().chat.completions.create(
        model=SEED_MODEL,
        temperature=0.2,
        messages=full_messages,
    )
    reply = {"role": "assistant", "content": completion.choices[0].message.content or ""}
    return {"messages": [*messages, reply]}


def _run_conversation(label: str, user_turns: list[str]) -> str:
    thread_id = str(uuid7())
    print(f"  [{label}] thread_id={thread_id}")
    history: list[dict[str, str]] = []
    for turn_idx, user_text in enumerate(user_turns, start=1):
        history.append({"role": "user", "content": user_text})
        result = chatbot_turn(
            history,
            langsmith_extra={
                "metadata": {"thread_id": thread_id, "demo_label": label, "turn": turn_idx},
                "tags": ["thread-dataset-aq-demo", label],
            },
        )
        history = result["messages"]
    return thread_id


CONVERSATIONS: dict[str, list[str]] = {
    "happy_path": [
        "What is LangSmith in one sentence?",
        "Does it work with frameworks other than LangChain?",
        "Great, thanks!",
    ],
    "frustrated_user": [
        "How do I sort a list of dicts by a key in Python?",
        "No, that's not what I asked. I want to sort in DESCENDING order by 'score'.",
        "You keep giving me the same answer. Forget it.",
    ],
    "grounded_qa": [
        (
            "Use only this snippet to answer my questions:\n"
            "---\n"
            "Project Aurora launched on 2024-11-12 with version 2.3 and supports "
            "PostgreSQL 15 and 16. The Aurora CLI binary is named `aurorad`.\n"
            "---\n"
            "When did Project Aurora launch?"
        ),
        "What database versions does it support?",
        "What's the name of the CLI binary?",
    ],
    "multi_step_task": [
        "Write a regex that matches US phone numbers like (555) 123-4567.",
        "Make it also accept dashes instead of parentheses, like 555-123-4567.",
        "Now make it tolerate an optional +1 country code at the start.",
    ],
}


def seed_all() -> list[str]:
    print(f"Seeding {len(CONVERSATIONS)} threads into LangSmith...")
    thread_ids: list[str] = []
    for label, turns in CONVERSATIONS.items():
        thread_ids.append(_run_conversation(label, turns))
    print(f"\nSeeded {len(thread_ids)} threads.")
    return thread_ids


if __name__ == "__main__":
    seed_all()
