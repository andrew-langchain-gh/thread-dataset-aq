"""CLI entry point for the LangSmith threads demo.

    uv run python main.py seed       # generate sample multi-turn threads
    uv run python main.py fetch      # list + reconstruct threads via the SDK
    uv run python main.py queue      # push threads into an annotation queue
    uv run python main.py dataset    # materialize threads into a dataset
    uv run python main.py evaluate   # run conversation-level experiments
    uv run python main.py all        # run every step in order

Pass `--mode regenerate` to `evaluate` to regenerate the final assistant turn
rather than scoring the captured conversation as-is.
"""
from __future__ import annotations

import argparse


def cmd_seed(_: argparse.Namespace) -> None:
    from seed_threads import seed_all

    seed_all()


def cmd_fetch(_: argparse.Namespace) -> None:
    from fetch_threads import print_thread_summary

    print_thread_summary()


def cmd_queue(_: argparse.Namespace) -> None:
    from annotation_queue import push_threads_to_queue

    push_threads_to_queue()


def cmd_dataset(_: argparse.Namespace) -> None:
    from build_dataset import build_dataset

    build_dataset()


def cmd_evaluate(args: argparse.Namespace) -> None:
    from run_experiment import run_experiment

    run_experiment(mode=args.mode)


def cmd_all(args: argparse.Namespace) -> None:
    for label, fn in [
        ("seed", cmd_seed),
        ("fetch", cmd_fetch),
        ("queue", cmd_queue),
        ("dataset", cmd_dataset),
        ("evaluate", cmd_evaluate),
    ]:
        print(f"\n=== {label} ===")
        fn(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="thread-dataset-aq")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("seed", help="Seed sample multi-turn threads")
    sub.add_parser("fetch", help="List + reconstruct threads via the SDK")
    sub.add_parser("queue", help="Push threads into an annotation queue")
    sub.add_parser("dataset", help="Materialize threads into a LangSmith dataset")

    evaluate = sub.add_parser("evaluate", help="Run offline experiments")
    evaluate.add_argument(
        "--mode",
        choices=["replay", "regenerate"],
        default="replay",
        help="replay = score captured threads; regenerate = re-run model on prefix",
    )

    all_cmd = sub.add_parser("all", help="Run seed, fetch, queue, dataset, evaluate")
    all_cmd.add_argument("--mode", choices=["replay", "regenerate"], default="replay")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    dispatch = {
        "seed": cmd_seed,
        "fetch": cmd_fetch,
        "queue": cmd_queue,
        "dataset": cmd_dataset,
        "evaluate": cmd_evaluate,
        "all": cmd_all,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
