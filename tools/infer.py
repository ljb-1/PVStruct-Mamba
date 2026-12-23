"""Predict class-index PNG masks for one image or a directory of image patches."""

import argparse
import pickle
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from pvstruct_mamba import PVStructMamba


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def read_state_dict(path, trust_checkpoint=False):
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=not trust_checkpoint)
    except pickle.UnpicklingError as exc:
        if trust_checkpoint:
            raise
        raise ValueError(
            "Safe checkpoint loading failed. For a trusted local MMEngine checkpoint "
            "with extra metadata, retry with --trust-checkpoint."
        ) from exc

    state = checkpoint.get("state_dict", checkpoint)
    if all(key.startswith("module.") for key in state):
        state = {key[7:]: value for key, value in state.items()}
    return state


def load_model(path, trust_checkpoint=False):
    state = read_state_dict(path, trust_checkpoint)
    key = "backbone.stage1.0.op.h_branch.dw.weight"
    if key not in state:
        raise ValueError(f"Missing {key}. Expected a PVStruct-Mamba state dict.")
    kernel = state[key].shape[-1]
    refine = any(key.startswith("decode_head.adaptive_p1.refine.") for key in state)
    model = PVStructMamba(hv_kernel_size=kernel, p1_with_refine=refine)
    model.load_state_dict(state, strict=True)
    return model.eval()


def image_pairs(source, output):
    """Resolve the full batch before inference, including same-stem collisions."""
    source = source.resolve(strict=True)
    output = output.resolve()
    if source.is_dir():
        if output == source or source in output.parents:
            raise ValueError("Choose an output directory outside the input tree.")
        images = sorted(p for p in source.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES
                        and p.is_file())
        root = source
    else:
        images = [source]
        root = source.parent
    if not images:
        raise ValueError(f"No supported images found in {source}")

    pairs = []
    seen = set()
    for image in images:
        mask = (output / image.relative_to(root).with_suffix(".png")).resolve()
        if output not in mask.parents or mask in seen or mask.exists():
            raise FileExistsError(f"Unsafe, duplicate or existing mask path: {mask}")
        seen.add(mask)
        pairs.append((image, mask))
    return pairs


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True, help="Image or image directory")
    parser.add_argument("--output", type=Path, required=True, help="Directory for 0/1 PNG masks")
    parser.add_argument("--device", choices=("cpu", "cuda"),
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--trust-checkpoint", action="store_true",
                        help="Allow unrestricted pickle loading. Use only for trusted local files.")
    args = parser.parse_args()
    pairs = image_pairs(args.input, args.output)
    model = load_model(args.checkpoint, args.trust_checkpoint).to(args.device)
    mean = torch.tensor([123.675, 116.28, 103.53], device=args.device)
    std = torch.tensor([58.395, 57.12, 57.375], device=args.device)
    for image, target in pairs:
        with Image.open(image) as patch:
            rgb = torch.from_numpy(np.array(patch.convert("RGB"))).to(args.device)
        batch = ((rgb.float() - mean) / std).permute(2, 0, 1).contiguous().unsqueeze(0)
        mask = model(batch).argmax(dim=1)[0].byte().cpu().numpy()
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            Image.fromarray(mask).save(stream, format="PNG")
        print(target)


if __name__ == "__main__":
    main()
