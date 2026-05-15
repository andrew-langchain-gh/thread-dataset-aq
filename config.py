"""Shared configuration for the LangSmith threads demo."""
from __future__ import annotations

import os
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv(override=True)

PROJECT_NAME = os.environ.get("LANGSMITH_PROJECT", "thread-dataset-aq")
DATASET_NAME = os.environ.get("DEMO_DATASET_NAME", "thread-dataset-aq-threads")
QUEUE_NAME = os.environ.get("DEMO_QUEUE_NAME", "thread-dataset-aq-review")
JUDGE_MODEL = os.environ.get("DEMO_JUDGE_MODEL", "gpt-4o-mini")
SEED_MODEL = os.environ.get("DEMO_SEED_MODEL", "gpt-4o-mini")

os.environ.setdefault("LANGSMITH_PROJECT", PROJECT_NAME)
os.environ.setdefault("LANGSMITH_TRACING", "true")


@lru_cache(maxsize=1)
def ls_client():
    from langsmith import Client

    return Client()


@lru_cache(maxsize=1)
def openai_client():
    from langsmith.wrappers import wrap_openai
    from openai import OpenAI

    return wrap_openai(OpenAI())


def workspace_url() -> str:
    workspace = os.environ.get("LANGSMITH_WORKSPACE_ID", "")
    return f"https://smith.langchain.com/o/{workspace}" if workspace else "https://smith.langchain.com"
