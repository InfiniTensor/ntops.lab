"""Sweep the ntops.lab operator catalog on an Ascend NPU through the AscendC backend.

Usage (run with NINETOOTHED_BACKEND=ascendc in the environment):

    python3 tools/ascend_sweep.py run  <op>            # one operator, human readable
    python3 tools/ascend_sweep.py shard <i> <n> --out <file.jsonl>
    python3 tools/ascend_sweep.py report <file.jsonl>  # aggregate summary

Each operator entry is imported from ``ntops_lab.testing.specs.<category>.<op>``,
which supplies ``make_inputs``, ``run_pytorch`` and (re-exported) the kernel
``run``.  Every record keeps the measured latency of both paths so the
speedup against torch_npu is auditable.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import signal
import statistics
import sys
import time
import traceback

ATOL = 1.0e-3
RTOL = 1.0e-3
WARMUP = 5
REPEATS = 20
OP_TIMEOUT = int(os.environ.get("NTOPS_SWEEP_TIMEOUT", "900"))


def _records():
    from ntops_lab import catalog

    return catalog.runnable_operators()


def _spec_name(record):
    return f"ntops_lab.testing.specs.{record.category.replace('/', '.')}.{record.op}"


class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout(f"operator exceeded {OP_TIMEOUT}s")


def _sync():
    import torch

    torch.npu.synchronize()


def _time_call(fn, warmup=WARMUP, repeats=REPEATS):
    import torch

    for _ in range(warmup):
        fn()
    _sync()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        _sync()
        samples.append((time.perf_counter() - start) * 1e6)
    return statistics.median(samples)


def _first(result):
    if isinstance(result, (list, tuple)):
        return result[0]
    return result


def _close(actual, expected):
    import torch

    if actual.shape != expected.shape:
        return False, float("inf"), f"shape {tuple(actual.shape)} != {tuple(expected.shape)}"
    if actual.dtype != expected.dtype:
        actual = actual.to(expected.dtype)
    if expected.dtype == torch.bool or not expected.is_floating_point():
        ok = torch.equal(actual, expected)
        return ok, (0.0 if ok else float("inf")), ""
    diff = (actual.float() - expected.float()).abs()
    finite = torch.isfinite(diff)
    max_err = float(diff[finite].max()) if bool(finite.any()) else float("inf")
    ok = bool(torch.allclose(actual, expected, atol=ATOL, rtol=RTOL, equal_nan=True))
    return ok, max_err, ""


def run_one(record, device="npu"):
    """Execute one operator end to end; always returns a JSON-serialisable dict."""
    import torch  # noqa: F401

    out = {
        "op": record.op,
        "category": record.category,
        "file": record.file,
        "status": "",
        "detail": "",
        "nt_us": None,
        "torch_us": None,
        "speedup": None,
        "max_abs_error": None,
    }
    try:
        spec = importlib.import_module(_spec_name(record))
    except Exception as exc:  # spec missing or import exploded
        out["status"] = "no_spec"
        out["detail"] = f"{type(exc).__name__}: {exc}"
        return out

    try:
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(OP_TIMEOUT)
        try:
            try:
                inputs = spec.make_inputs(device=device, dtype=torch.float32)
            except TypeError:
                inputs = tuple(
                    t.to(device) if hasattr(t, "to") else t for t in spec.make_inputs()
                )
            if not isinstance(inputs, tuple):
                inputs = (inputs,)

            actual = spec.run(*inputs)
            expected = spec.run_pytorch(*inputs)
            torch.npu.synchronize()

            ok, max_err, note = _close(_first(actual), _first(expected))
            out["max_abs_error"] = max_err
            out["status"] = "pass" if ok else "mismatch"
            out["detail"] = note
            if ok:
                nt_us = _time_call(lambda: spec.run(*inputs))
                torch_us = _time_call(lambda: spec.run_pytorch(*inputs))
                out["nt_us"] = round(nt_us, 2)
                out["torch_us"] = round(torch_us, 2)
                out["speedup"] = round(torch_us / nt_us, 3) if nt_us else None
        finally:
            signal.alarm(0)
    except _Timeout as exc:
        out["status"] = "timeout"
        out["detail"] = str(exc)
    except Exception as exc:
        out["status"] = "error"
        out["detail"] = f"{type(exc).__name__}: {exc}".replace("\n", " ")[:400]
    finally:
        try:
            import torch

            torch.npu.empty_cache()
        except Exception:
            pass
    return out


def _write(fh, record):
    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    fh.flush()


def cmd_run(args):
    from ntops_lab import catalog

    record = catalog.get_operator(args.op)
    print(json.dumps(run_one(record), indent=2, ensure_ascii=False))


def cmd_batch(args):
    """Run a slice of the catalog and report which operators beat torch."""
    from multiprocessing import get_context

    records = _records()
    window = records[args.start : args.start + args.count]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    context = get_context("spawn")
    results = []

    with context.Pool(args.workers) as pool:
        for result in pool.imap_unordered(_worker_entry, window):
            results.append(result)
            print(
                f"{len(results):>3}/{len(window)} {result['op']:<40} "
                f"{result['status']:<9} nt={result['nt_us']} "
                f"torch={result['torch_us']} x={result['speedup']}",
                flush=True,
            )

    with open(args.out, "w", encoding="utf-8") as fh:
        for result in sorted(results, key=lambda item: item["op"]):
            fh.write(json.dumps(result, ensure_ascii=False) + "\n")

    beat = [r for r in results if r["speedup"] and r["speedup"] > 1.0]
    timed = [r for r in results if r["speedup"]]
    failed = [r for r in results if r["status"] not in {"pass"}]

    print()
    print(f"window       : [{args.start}, {args.start + len(window)})")
    print(f"beat torch   : {len(beat)} / {len(timed)} benchmarked")
    print(f"not passing  : {len(failed)}")
    print()
    print("slowest first:")
    for result in sorted(timed, key=lambda item: item["speedup"])[:15]:
        print(
            f"  {result['op']:<40} {result['speedup']:>7.3f}x  "
            f"nt={result['nt_us']:>10} torch={result['torch_us']:>10}"
        )

    return 0


def _worker_entry(record):
    return run_one(record)


def cmd_shard(args):
    records = _records()
    mine = [r for i, r in enumerate(records) if i % args.shards == args.shard]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        for record in mine:
            result = run_one(record)
            _write(fh, result)
            print(
                f"[{args.shard}] {result['op']:<44} {result['status']:<9} "
                f"nt={result['nt_us']} torch={result['torch_us']} x={result['speedup']}",
                flush=True,
            )
    return 0


def cmd_report(args):
    rows = [json.loads(line) for line in open(args.path, encoding="utf-8") if line.strip()]
    total = len(rows)
    by_status = {}
    for row in rows:
        by_status[row["status"]] = by_status.get(row["status"], 0) + 1
    print(f"total   : {total}")
    for status, count in sorted(by_status.items(), key=lambda kv: -kv[1]):
        print(f"{status:<8}: {count}")
    timed = [r for r in rows if r["speedup"] is not None]
    if timed:
        faster = [r for r in timed if r["speedup"] > 1.0]
        ratios = sorted(r["speedup"] for r in timed)
        print(f"\nbenchmarked   : {len(timed)}")
        print(f"faster than torch: {len(faster)}")
        print(f"median speedup: {statistics.median(ratios):.3f}x")
        print(f"best          : {ratios[-1]:.3f}x")
    by_cat = {}
    for row in rows:
        entry = by_cat.setdefault(row["category"], {"n": 0, "pass": 0, "faster": 0})
        entry["n"] += 1
        entry["pass"] += row["status"] == "pass"
        entry["faster"] += bool(row["speedup"] and row["speedup"] > 1.0)
    print("\ncategory            n   pass  faster")
    for cat, entry in sorted(by_cat.items()):
        print(f"{cat:<16} {entry['n']:>5} {entry['pass']:>6} {entry['faster']:>7}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    run_parser = sub.add_parser("run")
    run_parser.add_argument("op")
    run_parser.set_defaults(func=cmd_run)

    shard_parser = sub.add_parser("shard")
    shard_parser.add_argument("shard", type=int)
    shard_parser.add_argument("shards", type=int)
    shard_parser.add_argument("--out", required=True)
    shard_parser.set_defaults(func=cmd_shard)

    batch_parser = sub.add_parser("batch")
    batch_parser.add_argument("start", type=int)
    batch_parser.add_argument("count", type=int)
    batch_parser.add_argument("--workers", type=int, default=6)
    batch_parser.add_argument("--out", required=True)
    batch_parser.set_defaults(func=cmd_batch)

    report_parser = sub.add_parser("report")
    report_parser.add_argument("path")
    report_parser.set_defaults(func=cmd_report)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
