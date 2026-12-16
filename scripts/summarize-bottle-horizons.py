"""Verify matched probabilities and summarize the 15 fixed horizon runs."""

import argparse
import json
from pathlib import Path

from cv_final_project.bottle_horizon_summary import summarize


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path, help="Directory containing h{frames}-seed{seed} outputs")
    args = cli.parse_args()
    print(json.dumps(summarize(args.root), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
