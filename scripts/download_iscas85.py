"""Download the ISCAS-85 benchmark netlists (.bench) into data/bench/.

Source: https://github.com/ispras/hdl-benchmarks (iscas85/bench).
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/ispras/hdl-benchmarks/master/iscas85/bench/{}.bench"
CIRCUITS = ["c17", "c432", "c499", "c880", "c1355", "c1908", "c2670", "c3540", "c5315",
            "c6288", "c7552"]


def main() -> int:
    out_dir = Path(__file__).resolve().parents[1] / "data" / "bench"
    out_dir.mkdir(parents=True, exist_ok=True)
    failed = []
    for name in CIRCUITS:
        dest = out_dir / f"{name}.bench"
        if dest.exists():
            print(f"{name}: already present")
            continue
        try:
            with urllib.request.urlopen(BASE.format(name), timeout=30) as r:
                dest.write_bytes(r.read())
            print(f"{name}: downloaded")
        except Exception as e:  # noqa: BLE001
            print(f"{name}: FAILED ({e})")
            failed.append(name)
    if failed:
        print("Some downloads failed; the experiments will use whatever is in data/bench/.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
