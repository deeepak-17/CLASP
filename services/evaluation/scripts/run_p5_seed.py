#!/usr/bin/env python3
"""One command for a P5 seed: A (base model) -> B (local-only) -> C (centralized).

Works on Windows, Linux and macOS. Runs the three arm scripts one after another
with the same Python, and prints start/exit lines so the log shows progress.

    python scripts/run_p5_seed.py --seed 0 --cuda --smoke     # 5-10 min test first
    python scripts/run_p5_seed.py --seed 0 --cuda             # seed 0: A + B + C (overnight)
    python scripts/run_p5_seed.py --seed 1 --cuda --skip-base # seeds 1, 2: A is deterministic, run once

--cuda = NVIDIA GPU with P1's NF4 setup (``--device cuda --nf4``). Without it: Mac (MPS).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cuda", action="store_true", help="NVIDIA GPU + NF4 (P1's setup)")
    ap.add_argument("--smoke", action="store_true", help="tiny run to check the setup")
    ap.add_argument("--skip-base", action="store_true", help="skip A (already run once)")
    ap.add_argument("--only", choices=["A", "B", "C"], help="run just one arm")
    args = ap.parse_args()

    dev = ["--device", "cuda", "--nf4"] if args.cuda else ["--device", "mps"]
    s = str(args.seed)
    if args.smoke:
        arms = {
            "A": ["run_base_model_eval.py", "--backend", "transformers", "--n", "3",
                  "--label", f"smoke-{'cuda' if args.cuda else 'mps'}", *dev],
            "B": ["run_local_only.py", "--seed", s, "--clients", "web/client-requests",
                  "--max-steps", "4", "--max-examples", "3", "--label", "smoke-s{seed}", *dev],
            "C": ["run_centralized.py", "--seed", s, "--max-steps", "4", "--max-examples", "2",
                  "--skip-ppl", "--label", "smoke-s{seed}", *dev],
        }
    else:
        arms = {
            "A": ["run_base_model_eval.py", "--backend", "transformers", "--n", "305",
                  "--label", f"seed{s}-full-{'cuda-nf4' if args.cuda else 'mps'}", *dev],
            "B": ["run_local_only.py", "--seed", s, *dev],
            "C": ["run_centralized.py", "--seed", s, *dev],
        }
    if args.only:
        arms = {args.only: arms[args.only]}
    elif args.skip_base:
        arms.pop("A")

    failed = 0
    for name, cmd in arms.items():
        print(f"=== {name} start {now()}", flush=True)
        code = subprocess.call([sys.executable, str(HERE / cmd[0]), *cmd[1:]], cwd=HERE.parent)
        print(f"=== {name} exit={code} {now()}", flush=True)
        failed += code != 0
    print("ALL DONE" if not failed else f"DONE with {failed} failed arm(s)", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
