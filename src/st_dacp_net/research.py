"""Run a seeded CPU experiment or verify a previously saved evaluation."""

import argparse
import hashlib
import json
import math
import platform
import random
import statistics
import sys
from importlib import metadata
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from . import study


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def digest(path):
    with path.open("rb") as stream:
        return (
            hashlib.file_digest(stream, "sha256").hexdigest()
            if hasattr(hashlib, "file_digest")
            else hashlib.sha256(stream.read()).hexdigest()
        )


def check_equal(actual, expected, path="evaluation"):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            raise ValueError(f"{path}: inconsistent fields")
        for key, value in expected.items():
            check_equal(actual[key], value, f"{path}.{key}")
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError(f"{path}: inconsistent sequence")
        for i, value in enumerate(expected):
            check_equal(actual[i], value, f"{path}[{i}]")
    elif isinstance(expected, float):
        if not math.isclose(actual, expected, rel_tol=1e-5, abs_tol=1e-6):
            raise ValueError(f"{path}: expected {expected}, got {actual}")
    elif actual != expected:
        raise ValueError(f"{path}: value changed")


def summary(runs):
    result = {}
    for key in runs[0]["evaluation"]["metrics"]:
        values = [run["evaluation"]["metrics"][key] for run in runs]
        if not all(math.isfinite(n) for n in values):
            raise ValueError(f"Non-finite {key}")
        result[key] = {"mean": statistics.mean(values), "sd": statistics.pstdev(values)}
    return result


def environment():
    versions = {"python": platform.python_version(), "platform": platform.system()}
    for package in (
        "torch",
        "torch-geometric",
        "numpy",
        "scipy",
        "scikit-learn",
        "networkx",
        "torchdiffeq",
        "pandas",
        "h5py",
        "threadpoolctl",
        "openpyxl",
    ):
        try:
            module = {"torch-geometric": "torch_geometric", "scikit-learn": "sklearn"}.get(
                package, package
            )
            if module in sys.modules:
                versions[package] = str(
                    getattr(sys.modules[module], "__version__", metadata.version(package))
                )
        except metadata.PackageNotFoundError:
            pass
    return versions


def execute(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, required=True, help="New run directory, or existing one with --verify"
    )
    parser.add_argument(
        "--reference",
        type=Path,
        help="Also check each seed against a published numerical reference",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Load trusted local checkpoints and compare with report.json",
    )
    parser.add_argument(
        "--input", type=Path, help="Input file. For a replay supply the same bytes."
    )
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--epochs", type=int)
    study.arguments(parser)
    args = parser.parse_args(argv)
    path = args.out / "report.json"
    config = {
        k: v for k, v in vars(args).items() if k not in {"out", "input", "verify", "reference"}
    }
    if args.reference and not args.verify:
        parser.error("--reference requires --verify")
    if args.verify:
        old = json.loads(path.read_text(encoding="utf-8"))
        if old.get("project") != __package__ or old.get("schema") != 1:
            raise ValueError("Wrong project or report format")
        if any(v is not None for v in config.values()):
            parser.error("Use --verify with --out and the original --input only")
        config = old["config"]
    else:
        for key, value in {"seeds": [7, 19, 42], "epochs": 5, **study.DEFAULTS}.items():
            if config[key] is None:
                config[key] = value
    seeds = config["seeds"]
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or any(not 0 <= s < 2**31 for s in seeds)
        or config["epochs"] < 1
    ):
        raise ValueError("Use distinct nonnegative seeds and positive epochs")
    fingerprint = digest(args.input) if args.input else "builtin-v1"
    if args.verify and (fingerprint != old["input_sha256"] or len(old["runs"]) != len(seeds)):
        raise ValueError("Input or seed count changed")
    if not args.verify:
        args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    report = {
        "project": __package__,
        "schema": 1,
        "config": config,
        "environment": environment(),
        "input_sha256": fingerprint,
        "runs": [],
    }
    with threadpool_limits(limits=1):
        for i, seed in enumerate(seeds):
            seed_all(seed)
            prepared = study.prepare(args.input, config, seed)
            target = args.out / f"seed-{seed}.pt"
            if args.verify:
                record = old["runs"][i]
                if record["seed"] != seed or record["sha256"] != digest(target):
                    raise ValueError("Unexpected checkpoint or seed")
                history = record["training"]
            else:
                model, history = study.train(prepared, config, seed)
                torch.save(model, target)
                del model
            seed_all(seed)
            state = torch.load(target, map_location="cpu", weights_only=True)
            evaluation = study.evaluate(prepared, state, config, seed)
            evaluation = json.loads(json.dumps(evaluation, allow_nan=False))
            if args.verify:
                check_equal(evaluation, record["evaluation"])
            report["runs"].append(
                {
                    "seed": seed,
                    "sha256": digest(target),
                    "training": history,
                    "evaluation": evaluation,
                }
            )
    report["summary"] = summary(report["runs"])
    if args.verify:
        check_equal(report["summary"], old["summary"], "summary")
    else:
        encoded = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
        with path.open("x", encoding="utf-8") as out:
            out.write(encoded + "\n")
    if args.reference:
        reference = json.loads(args.reference.read_text(encoding="utf-8"))
        for key in ("project", "input_sha256", "config", "summary"):
            check_equal(report[key], reference[key], key)
        check_equal(
            [{"seed": r["seed"], "metrics": r["evaluation"]["metrics"]} for r in report["runs"]],
            reference["runs"],
            "runs",
        )
    return report


def main():
    report = execute()
    print(
        json.dumps(
            {
                "mode": "verified" if "--verify" in sys.argv else "trained",
                "seeds": report["config"]["seeds"],
                "summary": report["summary"],
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
