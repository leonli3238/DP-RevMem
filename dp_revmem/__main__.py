"""Command line entry points. Replay and audit have no API or network dependency."""

from __future__ import annotations

import argparse
import csv
import json
import platform
from importlib.metadata import version
from pathlib import Path

from .experiments import ideal_rows, paired_bootstrap, summarize_source, sweep
from .extraction import MARGIN, MAX_TOKENS, Matcher, MiniLM
from .mechanisms import build_channel
from .nli import (
    HYPOTHESIS_TEMPLATE,
    MIN_ENTAILMENT,
    MIN_GAP,
    MIN_SIMILARITY,
    TOP_SLOTS,
    EntailmentMatcher,
)
from .resources import (
    CHECK_FILES,
    CHECK_MODEL,
    CHECK_REV,
    CONDITION,
    ENCODER_REV,
    FP32_FILES,
    MODELS,
    NLI_MODEL,
    NLI_REV,
    READER_FILES,
    READER_MODEL,
    READER_REV,
    TRACE_REV,
    reader_resources,
    resources,
    sha256,
)
from .rolling import WINDOW, WINDOWS, rolling_rows
from .scoring import SLOTS, collect
from .traces import FIRST, LAST
from .writer import THRESHOLD


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: round(v, 10) if isinstance(v, float) else v for k, v in row.items()}
            )


def replay(args: argparse.Namespace) -> None:
    build_channel("revmem", 2, args.epsilon, args.tau, reads=args.reads)
    inputs = resources(args.data, args.sources, nli=args.nli)
    rolling = args.command == "rolling"
    tables = (
        {"rolling": []}
        if rolling
        else {
            "ideal": ideal_rows(),
            "metrics": [],
            "coverage": [],
            "settings": [],
            "sweep": [],
            "paired": [],
        }
    )
    encoder = MiniLM(args.data / "encoder")
    match = EntailmentMatcher(encoder, args.data / "nli") if args.nli else Matcher(encoder)
    for source in args.sources:
        print(f"Replaying {source} / {CONDITION} ...", flush=True)
        if rolling:
            rows = rolling_rows(args.data, source, match, args.epsilon, args.tau, args.reads)
            tables["rolling"].extend(rows)
            print(
                f"  {WINDOWS} windows, {rows[0]['n']} slot-windows, {rows[0]['n_changed']} changes"
            )
            continue
        cases, coverage = collect(args.data, source, match)
        metrics, settings = summarize_source(source, cases, args.epsilon, args.tau, args.reads)
        tables["metrics"].extend(metrics)
        tables["settings"].extend(settings)
        tables["coverage"].extend(coverage)
        tables["sweep"].extend(sweep(source, cases))
        tables["paired"].extend(paired_bootstrap(source, metrics))
        print(
            f"  {sum(row['sessions'] for row in coverage)} sessions, "
            f"{sum(row['messages'] for row in coverage)} user messages; "
            f"{len(cases)} slots ({sum(c.changed for c in cases)} changed)",
            flush=True,
        )
        for row in metrics:
            if row["group"] == "all" and row["budget_unit"] == "slot":
                print(
                    f"  {row['method']:16s} S={row['stable_pair']:.4f} R={row['changed_pair']:.4f} "
                    f"F={row['false_flip']:.4f} A={row['min_pair']:.4f}"
                    + ("" if row["within_tau"] else "  F > tau")
                )
    for name, rows in tables.items():
        _write(args.out / f"{name}.csv", rows)
    metadata = {
        "task": "Offline preference labels; not official MemPABench scores",
        "scope": "See budget_unit: per-window, per-slot timeline or full-profile timeline"
        if rolling
        else "One public slot per episode; profile control splits epsilon across all slots",
        "source_models": {src: MODELS[src] for src in args.sources},
        "condition": CONDITION,
        "trace_revision": TRACE_REV,
        "encoder": "sentence-transformers/all-MiniLM-L6-v2",
        "encoder_revision": ENCODER_REV,
        "encoder_max_tokens": MAX_TOKENS,
        "clock": [1, WINDOW] if rolling else [FIRST, LAST],
        "windows": WINDOWS if rolling else 1,
        "slots_per_persona": len(SLOTS),
        "threshold": THRESHOLD,
        "margin": None if args.nli else MARGIN,
        "reranker": {
            "model": NLI_MODEL,
            "revision": NLI_REV,
            "max_slots_per_session": TOP_SLOTS,
            "minimum_similarity": MIN_SIMILARITY,
            "minimum_entailment": MIN_ENTAILMENT,
            "minimum_gap": MIN_GAP,
            "hypothesis_template": HYPOTHESIS_TEMPLATE,
        }
        if args.nli
        else None,
        "target_epsilon": args.epsilon,
        "target_tau": args.tau,
        "reads_per_version": args.reads,
        "versions": {
            "python": platform.python_version(),
            **{
                pkg: version(pkg)
                for pkg in ("numpy", "onnxruntime", "tokenizers", "pyarrow", "PyYAML")
            },
        },
        "sha256": inputs,
    }
    (args.out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Results: {args.out}")


def snapshots(args: argparse.Namespace) -> None:
    from .decode import PREFIX, PRIMARY
    from .reader import MAX_TOKENS as ANSWER_LIMIT
    from .snapshot_eval import INTERVALS, ONLINE_LIMIT, REPEATS, evaluate

    sources = tuple(dict.fromkeys(args.sources))
    inputs = resources(args.data, tuple(dict.fromkeys((PRIMARY, *sources))))
    tables, counts = evaluate(
        args.data, args.bank, sources, args.epsilon, args.check_bank, args.fp32_bank
    )
    for name, rows in tables.items():
        _write(args.out / f"{name}.csv", rows)
    metadata = {
        "task": "Offline snapshot/view experiment, NOT official MemPABench scores",
        "sources": sources,
        "trace_revision": TRACE_REV,
        "condition": CONDITION,
        "probe_round": 1,
        "clock": [FIRST, LAST],
        "refresh_schedules": [list(range(FIRST, LAST + 1, step)) for step in INTERVALS],
        "epsilon": args.epsilon,
        "repeats_per_question": REPEATS,
        "online_limit": ONLINE_LIMIT,
        "encoder_revision": ENCODER_REV,
        "threshold": THRESHOLD,
        "margin": MARGIN,
        "reader": READER_MODEL,
        "reader_revision": READER_REV,
        "reader_files_sha256": READER_FILES,
        "secondary": {
            "reader": CHECK_MODEL,
            "reader_revision": CHECK_REV,
            "reader_files_sha256": CHECK_FILES,
            "bank_sha256": sha256(args.check_bank),
            "scope": "controlled tasks only",
        }
        if args.check_bank
        else None,
        "fp32": {
            "reader": READER_MODEL,
            "reader_revision": READER_REV,
            "reader_files_sha256": FP32_FILES,
            "bank_sha256": sha256(args.fp32_bank),
            "scope": "controlled tasks only",
        }
        if args.fp32_bank
        else None,
        "decoding": "CPU greedy, one prompt at a time; int8 except for fp32 control",
        "max_answer_tokens": ANSWER_LIMIT,
        "prefix_source": PRIMARY,
        "prefix_tokens": PREFIX,
        "counts": counts,
        "bank_sha256": sha256(args.bank),
        "input_sha256": inputs,
        "versions": {pkg: version(pkg) for pkg in ("onnxruntime", "tokenizers", "numpy")},
    }
    (args.out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Results: {args.out}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="dp-revmem")
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("download", help="fetch public data and encoder, verify SHA-256")
    download.add_argument("--reader", action="store_true", help="include the Qwen CPU reader")
    download.add_argument("--check-reader", action="store_true", help="also fetch Qwen 1.5B")
    download.add_argument("--fp32-reader", action="store_true", help="also fetch Qwen 0.5B FP32")
    audit = commands.add_parser("audit", help="enumerate the ideal channels, no data needed")
    run = commands.add_parser("replay", help="evaluate the frozen writer on cached public traces")
    roll = commands.add_parser(
        "rolling", help="evaluate repeated releases on nine disjoint windows"
    )
    generate = commands.add_parser("decode", help="decode the question/response bank on CPU")
    views = commands.add_parser("snapshot", help="evaluate DP retrieval with a frozen reader bank")
    bank = Path("runs/snapshot/answers.jsonl")
    generate.add_argument("--data", type=Path, default=Path("data"))
    generate.add_argument("--out", type=Path)
    variant = generate.add_mutually_exclusive_group()
    variant.add_argument("--check-reader", action="store_true", help="1.5B, controls only")
    variant.add_argument("--fp32-reader", action="store_true", help="0.5B FP32, controls only")
    views.add_argument("--data", type=Path, default=Path("data"))
    views.add_argument("--sources", nargs="+", choices=tuple(MODELS), default=["deepseek"])
    views.add_argument("--epsilon", type=float, default=2.0)
    views.add_argument("--bank", type=Path, default=bank)
    views.add_argument("--check-bank", type=Path, help="optional 1.5B control responses")
    views.add_argument("--fp32-bank", type=Path, help="optional full-precision control responses")
    views.add_argument("--out", type=Path, default=Path("runs/snapshot"))
    for cmd in (download, run, roll):
        cmd.add_argument("--data", type=Path, default=Path("data"))
        cmd.add_argument("--sources", nargs="+", choices=tuple(MODELS), default=["deepseek"])
        cmd.add_argument("--nli", action="store_true", help="include the optional NLI reranker")
    audit.add_argument("--out", type=Path, default=Path("runs/audit"))
    run.add_argument("--out", type=Path, default=Path("runs/replay"))
    roll.add_argument("--out", type=Path, default=Path("runs/rolling"))
    for cmd in (run, roll):
        cmd.add_argument("--epsilon", type=float, default=2.0)
        cmd.add_argument("--tau", type=float, default=0.15)
        cmd.add_argument("--reads", type=int, default=10, help="fixed number of reads per version")
    args = parser.parse_args()
    if args.command == "decode":
        from .decode import decode

        suffix = "_1.5b" if args.check_reader else "_fp32" if args.fp32_reader else ""
        default = bank.with_stem(bank.stem + suffix)
        decode(args.data, args.out or default, check=args.check_reader, fp32=args.fp32_reader)
    elif args.command == "snapshot":
        snapshots(args)
    elif args.command == "audit":
        rows = ideal_rows()
        _write(args.out / "ideal.csv", rows)
        print(f"Verified {len(rows)} channel configurations. Results: {args.out}/ideal.csv")
    else:
        args.sources = tuple(dict.fromkeys(args.sources))
        if args.command == "download":
            files = resources(args.data, args.sources, fetch=True, nli=args.nli)
            if args.reader:
                files.update(reader_resources(args.data, fetch=True))
            if args.check_reader:
                files.update(reader_resources(args.data, fetch=True, check=True))
            if args.fp32_reader:
                files.update(reader_resources(args.data, fetch=True, fp32=True))
            print(f"Verified {len(files)} files in {args.data}")
        else:
            replay(args)


if __name__ == "__main__":
    main()
