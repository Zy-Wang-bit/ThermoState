"""
Entrypoint to regenerate Figures 1-3 in `figures/`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate manuscript Figures 1-3 in figures/.")
    parser.parse_args()

    from make_fig1 import make_fig1_architecture
    from make_fig2 import make_fig2_benchmarks_and_cycles
    from make_fig3 import make_fig3_frustration_and_tp53

    make_fig1_architecture()
    make_fig2_benchmarks_and_cycles()
    make_fig3_frustration_and_tp53()


if __name__ == "__main__":
    main()
