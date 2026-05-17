#!/usr/bin/env python3
"""Run full project pipeline: training + agent demo."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> None:
    print("=" * 60)
    print("1/2 — Derin öğrenme deneyleri")
    print("=" * 60)
    subprocess.check_call([sys.executable, str(ROOT / "src" / "train.py")])

    print("\n" + "=" * 60)
    print("2/2 — Çok-etmenli Agentic AI demosu")
    print("=" * 60)
    subprocess.check_call([sys.executable, str(ROOT / "agents" / "orchestrator.py")])

    print("\nTamamlandı. Sonuçlar: results/")


if __name__ == "__main__":
    main()
