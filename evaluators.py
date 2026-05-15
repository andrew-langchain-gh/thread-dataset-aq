"""Conversation-level evaluators for the threads dataset.

Each evaluator receives:
    inputs: the dataset example's `inputs` dict (we put the full message list here)
    outputs: whatever the target function returned (we mirror `messages` through)
    reference_outputs: optional, captured from dataset `outputs`

They return a dict with `key`, `score`, `comment` so LangSmith can render them.
The three LLM-as-judge evaluators use `gpt-4o-mini` with JSON output.
"""
from __future__ import annotations

import json
from typing import Any

from config import JUDGE_MODEL, openai_client


def _messages(inputs: dict, outputs: dict) -> list[dict[str, Any]]:
    """The target may return a `messages` list; otherwise fall back to inputs."""
    if isinstance(outputs, dict) and isinstance(outputs.get("messages"), list):
        return outputs["messages"]
    return inputs.get("messages", []) if isinstance(inputs, dict) else []


def _render(messages: list[dict[str, Any]]) -> str:
    return "\n".join(
        f"{m.get('role', '?').upper()}: {m.get('content', '')}" for m in messages
    )


def _judge(system: str, user: str) -> dict[str, Any]:
    completion = openai_client().chat.completions.create(
        model=JUDGE_MODEL,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    raw = completion.choices[0].message.content or "{}"
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"score": 0, "reason": f"unparseable judge output: {raw[:200]}"}


def user_satisfaction(inputs: dict, outputs: dict) -> dict[str, Any]:
    conversation = _render(_messages(inputs, outputs))
    parsed = _judge(
        system=(
            "You evaluate how satisfied a user appears at the end of a multi-turn "
            "conversation with an AI assistant. Respond ONLY with JSON of the form "
            '{"score": <float 0..1>, "reason": "<one sentence>"}. Use signals like '
            "thanks, frustration, repeated questions, abrupt exits."
        ),
        user=f"Conversation:\n{conversation}\n\nScore the user's apparent satisfaction.",
    )
    return {
        "key": "user_satisfaction",
        "score": float(parsed.get("score", 0)),
        "comment": parsed.get("reason", ""),
    }


def goal_completion(inputs: dict, outputs: dict) -> dict[str, Any]:
    conversation = _render(_messages(inputs, outputs))
    parsed = _judge(
        system=(
            "You judge whether the assistant satisfied the user's overall goal "
            "across an entire conversation. Respond ONLY with JSON: "
            '{"score": 0 or 1, "reason": "<one sentence>"}. 1 = clearly satisfied, '
            "0 = not satisfied or only partially."
        ),
        user=f"Conversation:\n{conversation}\n\nDid the assistant complete the user's goal?",
    )
    score = parsed.get("score", 0)
    try:
        score = 1 if int(score) >= 1 else 0
    except (TypeError, ValueError):
        score = 0
    return {
        "key": "goal_completion",
        "score": score,
        "comment": parsed.get("reason", ""),
    }


def conversation_efficiency(inputs: dict, outputs: dict) -> dict[str, Any]:
    messages = _messages(inputs, outputs)
    user_turns = max(1, sum(1 for m in messages if m.get("role") == "user"))
    score = 1.0 / user_turns
    return {
        "key": "conversation_efficiency",
        "score": round(score, 4),
        "comment": f"{user_turns} user turn(s); score = 1 / turns",
    }


def groundedness(inputs: dict, outputs: dict) -> dict[str, Any]:
    conversation = _render(_messages(inputs, outputs))
    parsed = _judge(
        system=(
            "You judge whether the assistant's claims are grounded in the conversation "
            "itself (user-provided context, prior turns) versus invented. Respond ONLY "
            'with JSON: {"score": <float 0..1>, "reason": "<one sentence>"}. '
            "1 = fully grounded, 0 = clearly hallucinated."
        ),
        user=(
            f"Conversation:\n{conversation}\n\nAre the assistant's responses grounded "
            "in information present in the conversation?"
        ),
    )
    return {
        "key": "groundedness",
        "score": float(parsed.get("score", 0)),
        "comment": parsed.get("reason", ""),
    }


ALL_EVALUATORS = [
    user_satisfaction,
    goal_completion,
    conversation_efficiency,
    groundedness,
]
