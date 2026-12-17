"""Run the complete study, or check committed aggregate files without model fitting."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MANIFEST = "SHA256SUMS"
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))


def csv_bytes(rows: list[dict]) -> bytes:
    def render(value):
        if isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError("Refusing to publish a non-finite statistic")
            number = format(value, ".8f")
            return "0.00000000" if number == "-0.00000000" else number
        return value

    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        if row.keys() != rows[0].keys():
            raise ValueError("Inconsistent result schema")
        writer.writerow({k: render(v) for k, v in row.items()})
    return stream.getvalue().encode("utf-8")


def encode(tables: dict) -> dict[str, bytes]:
    files = {}
    for name, data in tables.items():
        if isinstance(data, list):
            files[name + ".csv"] = csv_bytes(data)
        else:
            text = json.dumps(data, indent=2, allow_nan=False) + "\n"
            files[name + ".json"] = text.encode("utf-8")
    return files


def manifest(files: dict[str, bytes]) -> bytes:
    lines = [f"{hashlib.sha256(files[name]).hexdigest()}  {name}\n" for name in sorted(files)]
    return "".join(lines).encode("ascii")


def verify(directory: Path, expected: dict[str, bytes] | None = None) -> None:
    files = {p.name: p.read_bytes() for p in directory.iterdir() if p.suffix in (".json", ".csv")}
    if not files or manifest(files) != (directory / MANIFEST).read_bytes():
        raise RuntimeError("Aggregate files and SHA256SUMS disagree")
    if expected is not None and expected != files:
        changed = sorted(
            k for k in expected.keys() | files.keys() if expected.get(k) != files.get(k)
        )
        raise RuntimeError("Reproduction differed in " + ", ".join(changed))


def build() -> dict[str, bytes]:
    from threadpoolctl import threadpool_limits

    from rule_lab.design import REPLICATES
    from rule_lab.risk import curves
    from rule_lab.confirmation import confirmation
    from rule_lab.report import tabulate, trial

    runs = []
    with threadpool_limits(limits=1):
        for i in range(REPLICATES):
            runs.append(trial(i))
            if (i + 1) % 10 == 0:
                print(f"Completed {i + 1}/{REPLICATES} paired datasets", flush=True)
        tables = tabulate(runs)
        print("Running the separate confirmation on unused replicate IDs", flush=True)
        tables["confirmation"] = confirmation()
        tables["risk"], tables["support"] = curves()
    return encode(tables)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument(
        "--checksums", action="store_true", help="Only check existing result hashes"
    )
    actions.add_argument(
        "--write", action="store_true", help="Regenerate and replace aggregate files"
    )
    args = parser.parse_args()
    if args.checksums:
        verify(RESULTS)
        print("Aggregate file hashes match.")
        return
    if not args.write:
        verify(RESULTS)
    files = build()
    if args.write:
        RESULTS.mkdir(exist_ok=True)
        for name, content in files.items():
            (RESULTS / name).write_bytes(content)
        (RESULTS / MANIFEST).write_bytes(manifest(files))
    verify(RESULTS, files)
    print(f"Verified {len(files)} result files and their SHA-256 hashes.")
    import unittest

    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    checked = unittest.TextTestRunner().run(suite)
    if not checked.wasSuccessful() or not checked.testsRun:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
