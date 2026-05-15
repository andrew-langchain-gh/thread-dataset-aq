"""Run offline experiments over the threads dataset.

Two modes:
- replay (default): target echoes the captured conversation, so evaluators
  score the real production thread as it happened.
- regenerate: target drops the captured final assistant turn and asks the model
  to produce a new reply, so evaluators score *the candidate model's* attempt.
  Useful for comparing models or prompts against the same conversation prefixes.
"""
from __future__ import annotations

from typing import Any

from config import DATASET_NAME, SEED_MODEL, ls_client, openai_client
from evaluators import ALL_EVALUATORS


SYSTEM_PROMPT = (
    "You are a concise technical assistant. Answer in 1-3 sentences unless the "
    "user explicitly asks for more detail. Use only information present in the "
    "conversation; if you are unsure, say so."
)


def _replay_target(inputs: dict) -> dict[str, Any]:
    return {"messages": inputs.get("messages", [])}


def _regenerate_target(inputs: dict) -> dict[str, Any]:
    history = list(inputs.get("messages", []))
    # Drop trailing assistant turns; regenerate from the last user message.
    while history and history[-1].get("role") == "assistant":
        history.pop()
    if not history:
        return {"messages": []}

    completion = openai_client().chat.completions.create(
        model=SEED_MODEL,
        temperature=0.2,
        messages=[{"role": "system", "content": SYSTEM_PROMPT}, *history],
    )
    reply = {"role": "assistant", "content": completion.choices[0].message.content or ""}
    return {"messages": [*history, reply]}


def run_experiment(mode: str = "replay") -> None:
    if mode not in {"replay", "regenerate"}:
        raise ValueError(f"unknown mode: {mode}")

    target = _replay_target if mode == "replay" else _regenerate_target
    prefix = f"thread-quality-{mode}"

    print(f"Running experiment '{prefix}' over dataset '{DATASET_NAME}'...")
    results = ls_client().evaluate(
        target,
        data=DATASET_NAME,
        evaluators=ALL_EVALUATORS,
        experiment_prefix=prefix,
        max_concurrency=4,
        metadata={"models": [f"openai:{SEED_MODEL}"], "mode": mode},
    )

    experiment_name = getattr(results, "experiment_name", None) or prefix
    print(f"\nExperiment '{experiment_name}' submitted.")
    print("Open the LangSmith UI and navigate to Datasets & Testing to view results.")


if __name__ == "__main__":
    import sys

    mode_arg = sys.argv[1] if len(sys.argv) > 1 else "replay"
    run_experiment(mode_arg)
