"""Strip training metadata and export a strictly verified state dict."""

import argparse
from pathlib import Path

import torch

from .infer import load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--trust-checkpoint", action="store_true",
                        help="Permit unrestricted loading of trusted local checkpoint metadata")
    args = parser.parse_args()
    model = load_model(args.checkpoint, args.trust_checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        torch.save(model.state_dict(), stream)
    print(f"Saved {sum(p.numel() for p in model.parameters()):,} parameters to {args.output}")


if __name__ == "__main__":
    main()
