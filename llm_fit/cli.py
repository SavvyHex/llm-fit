"""Command line interface.

Commands:
  detect       print what llm-fit sees about this machine
  bench        run llama.cpp over models and store the results
  fit          answer "what can this machine run" from stored results
  leaderboard  render the results store as a static HTML page
  export       dump the store as JSON
  import       load JSON rows into the store
  demo         generate the synthetic example in examples/dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Optional

from . import __version__, bench, dryrun, hardware, leaderboard, store

USABLE_TG_HELP = (
    "generation speed bar in tokens/second; 5 is about human reading speed, "
    "8-10 is comfortable interactive use"
)


def _parse_contexts(value: str) -> tuple[int, ...]:
    try:
        contexts = tuple(int(part) for part in value.replace(" ", "").split(",") if part)
    except ValueError:
        raise argparse.ArgumentTypeError(f"context lengths must be integers, got {value!r}")
    if not contexts or any(c <= 0 for c in contexts):
        raise argparse.ArgumentTypeError("context lengths must be positive integers")
    return contexts


def cmd_detect(args: argparse.Namespace) -> int:
    machine = hardware.detect()
    if args.json:
        print(json.dumps(machine.to_dict(), indent=2))
        return 0
    print(f"hardware class : {machine.hardware_class}")
    print(f"cpu            : {machine.cpu_model}")
    print(f"cores          : {machine.physical_cores} physical / {machine.logical_cores} logical")
    print(f"memory         : {machine.total_ram_gb:g} GB total, {machine.available_ram_gb:g} GB available")
    print(f"gpu            : {machine.gpu or 'none detected'}")
    if machine.device_model:
        print(f"device model   : {machine.device_model}")
    print(f"os             : {machine.os_name} ({machine.arch})")
    backend = bench.available_backend()
    print(f"llama.cpp      : {backend or 'not found (set LLM_FIT_LLAMA_BENCH or LLM_FIT_LLAMA_SERVER)'}")
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    conn = store.connect(args.store)
    contexts = args.context

    if args.dry_run:
        machine = hardware.detect()
        runs = dryrun.runs_for_hardware(machine, contexts=contexts)
        if not runs:
            print("dry run produced no rows for this machine", file=sys.stderr)
            return 1
        store.insert_many(conn, runs)
        print(f"dry run: wrote {len(runs)} synthetic rows for {machine.hardware_class} to {args.store}")
        print("these are generated numbers, not measurements")
        return 0

    if not args.models:
        print("bench needs at least one model path (or --dry-run)", file=sys.stderr)
        return 2
    backend = bench.available_backend()
    if backend is None:
        print(
            "llama.cpp not found: install it, point LLM_FIT_LLAMA_BENCH / "
            "LLM_FIT_LLAMA_SERVER at the binaries, or use --dry-run",
            file=sys.stderr,
        )
        return 1

    machine = hardware.detect()
    print(f"machine: {machine.hardware_class} ({machine.cpu_model}, {machine.total_ram_gb:g} GB)")
    print(f"backend: {backend}")
    threads = args.threads or machine.physical_cores
    failures = 0
    for model_path in args.models:
        if not os.path.isfile(model_path):
            print(f"skip {model_path}: no such file", file=sys.stderr)
            failures += 1
            continue
        print(f"\n{os.path.basename(model_path)}")
        for context_len in contexts:
            try:
                output = bench.measure(
                    model_path,
                    context_len,
                    threads=threads,
                    repeats=args.repeats,
                    backend=args.backend,
                    timeout=args.timeout,
                )
            except (RuntimeError, TimeoutError, bench.LlamaCppMissing, OSError) as exc:
                print(f"  ctx {context_len}: failed - {exc}", file=sys.stderr)
                failures += 1
                continue
            meta = bench.infer(model_path, params_b=args.params_b, quant=args.quant)
            run = bench.make_run(machine, meta, context_len, output, threads=threads)
            store.insert_run(conn, run)
            print(
                f"  ctx {context_len}: {output.tg_tok_s} tok/s gen, "
                f"{output.pp_tok_s} tok/s prompt, {output.ram_peak_gb} GB peak, "
                f"{output.wall_time_s}s"
            )
    print(f"\nstored in {args.store}")
    return 1 if failures else 0


def cmd_fit(args: argparse.Namespace) -> int:
    conn = store.connect(args.store)
    if args.dry_run:
        machine = hardware.detect()
        runs = dryrun.runs_for_hardware(machine)
        if runs:
            store.insert_many(conn, runs)
    else:
        machine = hardware.detect()

    rows = store.all_runs(conn, hardware_class=machine.hardware_class)
    if not rows:
        print(
            f"no runs stored for {machine.hardware_class}. Run `llm-fit bench` first "
            "(or `llm-fit bench --dry-run`).",
            file=sys.stderr,
        )
        return 1

    blocks = leaderboard.aggregate(rows, min_tg=args.min_tg)
    block = blocks[0]
    print(f"machine        : {machine.hardware_class}")
    print(f"cpu            : {machine.cpu_model} ({machine.physical_cores} cores)")
    print(f"memory         : {machine.total_ram_gb:g} GB")
    print(f"usable bar     : {args.min_tg:g} tok/s generation")
    synthetic = " (synthetic dry-run data)" if block.synthetic else ""
    print(f"runs on record : {len(rows)}{synthetic}")
    pick = block.largest_usable
    if pick is None:
        print("\nNo measured run clears the bar on this machine.")
        return 0
    print(f"\nLargest model at a usable speed: {pick.model_name} {pick.quant}")
    print(
        f"  {pick.tg_tok_s:g} tok/s generation, {pick.pp_tok_s:g} tok/s prompt processing, "
        f"{pick.context_len:,} token context, {pick.ram_peak_gb:g} GB peak RAM"
    )
    slower = [row for row in block.rows if row.params_b and pick.params_b and row.params_b > pick.params_b]
    if slower:
        biggest = max(slower, key=lambda row: row.params_b or 0)
        print(
            f"  {biggest.model_name} {biggest.quant} is recorded at {biggest.tg_tok_s:g} tok/s "
            "(below the bar)"
        )
    return 0


def cmd_leaderboard(args: argparse.Namespace) -> int:
    conn = store.connect(args.store)
    rows = store.all_runs(conn)
    if not rows:
        print(f"no runs in {args.store}; run `llm-fit bench` first", file=sys.stderr)
        return 1
    html = leaderboard.render_html(rows, min_tg=args.min_tg, title=args.title)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        handle.write(html)
    synthetic = sum(1 for row in rows if row.get("synthetic"))
    print(f"wrote {args.out} ({len(rows)} runs across {len(store.classes(conn))} hardware classes)")
    if synthetic:
        print(f"note: {synthetic} of those rows are synthetic (--dry-run) and the page says so")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    conn = store.connect(args.store)
    count = store.export_json(conn, args.out)
    print(f"wrote {args.out} ({count} runs)")
    return 0


def cmd_import(args: argparse.Namespace) -> int:
    conn = store.connect(args.store)
    count = store.import_json(conn, args.file)
    print(f"imported {count} runs into {args.store}")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    out = args.out
    os.makedirs(out, exist_ok=True)
    db_path = os.path.join(out, "results.db")
    if os.path.exists(db_path):
        os.remove(db_path)
    conn = store.connect(db_path)
    runs = dryrun.all_runs()
    store.insert_many(conn, runs)
    json_path = os.path.join(out, "sample-results.json")
    store.export_json(conn, json_path)
    html_path = os.path.join(out, "leaderboard.html")
    with open(html_path, "w", encoding="utf-8") as handle:
        handle.write(leaderboard.render_html(store.all_runs(conn), min_tg=args.min_tg))
    os.remove(db_path)
    print(f"synthetic demo written to {out}")
    print(f"  {json_path}  ({len(runs)} rows)")
    print(f"  {html_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-fit",
        description="Measure what a machine can actually run: local LLMs benchmarked through llama.cpp.",
    )
    parser.add_argument("--version", action="version", version=f"llm-fit {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    detect = sub.add_parser("detect", help="print detected hardware")
    detect.add_argument("--json", action="store_true", help="machine-readable output")
    detect.set_defaults(func=cmd_detect)

    bench_cmd = sub.add_parser("bench", help="benchmark models with llama.cpp")
    bench_cmd.add_argument("models", nargs="*", help="paths to .gguf files")
    bench_cmd.add_argument("--context", type=_parse_contexts, default=bench.DEFAULT_CONTEXTS,
                           help="comma-separated context lengths (default 2048,4096)")
    bench_cmd.add_argument("--threads", type=int, default=None,
                           help="threads to use (default: physical core count)")
    bench_cmd.add_argument("--repeats", type=int, default=bench.DEFAULT_REPEATS,
                           help="llama-bench repetitions per measurement (default 3)")
    bench_cmd.add_argument("--backend", choices=("auto", "llama-bench", "llama-server"),
                           default="auto", help="which llama.cpp binary to drive")
    bench_cmd.add_argument("--store", default=store.DEFAULT_DB, help="results database")
    bench_cmd.add_argument("--dry-run", action="store_true",
                           help="write synthetic rows instead of running models")
    bench_cmd.add_argument("--params-b", type=float, default=None,
                           help="override the parameter count inferred from the filename")
    bench_cmd.add_argument("--quant", default=None,
                           help="override the quantisation inferred from the filename")
    bench_cmd.add_argument("--timeout", type=int, default=1800, help="per-measurement timeout, seconds")
    bench_cmd.set_defaults(func=cmd_bench)

    fit = sub.add_parser("fit", help="answer what this machine can run, from stored results")
    fit.add_argument("--store", default=store.DEFAULT_DB, help="results database")
    fit.add_argument("--min-tg", type=float, default=leaderboard.DEFAULT_MIN_TG, help=USABLE_TG_HELP)
    fit.add_argument("--dry-run", action="store_true", help="use synthetic rows for this machine")
    fit.set_defaults(func=cmd_fit)

    lb = sub.add_parser("leaderboard", help="render the static HTML leaderboard")
    lb.add_argument("--store", default=store.DEFAULT_DB, help="results database")
    lb.add_argument("--out", default="leaderboard.html", help="output HTML file")
    lb.add_argument("--min-tg", type=float, default=leaderboard.DEFAULT_MIN_TG, help=USABLE_TG_HELP)
    lb.add_argument("--title", default="llm-fit leaderboard", help="page title")
    lb.set_defaults(func=cmd_leaderboard)

    export = sub.add_parser("export", help="dump the store as JSON")
    export.add_argument("--store", default=store.DEFAULT_DB, help="results database")
    export.add_argument("--out", default="results.json", help="output JSON file")
    export.set_defaults(func=cmd_export)

    imp = sub.add_parser("import", help="load JSON rows into the store")
    imp.add_argument("--store", default=store.DEFAULT_DB, help="results database")
    imp.add_argument("--file", required=True, help="JSON file of runs")
    imp.set_defaults(func=cmd_import)

    demo = sub.add_parser("demo", help="write the synthetic example to a directory")
    demo.add_argument("--out", default="examples/dry-run", help="output directory")
    demo.add_argument("--min-tg", type=float, default=leaderboard.DEFAULT_MIN_TG, help=USABLE_TG_HELP)
    demo.set_defaults(func=cmd_demo)
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
