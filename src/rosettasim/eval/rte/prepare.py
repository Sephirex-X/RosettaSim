"""Unified command line entry point for RTE preprocessing."""

from __future__ import annotations

import argparse
import runpy
import sys


MODULES = {
    "latents": "src.rosettasim.eval.rte.latents",
    "global-features": "src.rosettasim.eval.rte.features",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=MODULES)
    if len(sys.argv) < 2 or sys.argv[1] not in MODULES:
        parser.parse_args()
        return

    stage = sys.argv[1]
    remaining = sys.argv[2:]
    if stage == "global-features" and "--dump_log" not in remaining:
        remaining.insert(0, "--dump_log")
    module = MODULES[stage]
    sys.argv = [module, *remaining]
    runpy.run_module(module, run_name="__main__")


if __name__ == "__main__":
    main()
