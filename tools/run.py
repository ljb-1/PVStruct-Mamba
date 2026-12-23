"""Train or test PVStruct-Mamba with the MMSegmentation runner."""

import argparse
import os
from pathlib import Path

from mmengine.config import Config, DictAction


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "test"))
    parser.add_argument("config", type=Path)
    parser.add_argument("--data-root", type=Path, help="Folder containing img_dir and ann_dir")
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--seed", type=int, help="Override the seed in the config")
    parser.add_argument("--resume", action="store_true", help="Resume latest checkpoint in work-dir")
    parser.add_argument("--checkpoint", type=Path, help="Local weights, required for testing")
    parser.add_argument("--trust-checkpoint", action="store_true",
                        help="Permit unrestricted loading of trusted checkpoint metadata")
    parser.add_argument("--pred-dir", type=Path, help="Write class-index PNG predictions during test")
    parser.add_argument("--cfg-options", nargs="+", action=DictAction,
                        help="MMEngine overrides, e.g. train_dataloader.num_workers=0")
    args = parser.parse_args()
    if args.action == "test" and args.resume:
        parser.error("test does not accept --resume")
    if args.action == "test" and args.checkpoint is None:
        parser.error("test requires --checkpoint pointing to your trained weights")
    if args.action == "train" and (args.checkpoint or args.pred_dir or args.trust_checkpoint):
        parser.error("--checkpoint, --pred-dir and --trust-checkpoint are test options")
    return args


def prepare_config(cfg, args):
    config_seed = cfg.randomness.seed
    if args.seed is not None:
        cfg.randomness.seed = args.seed
    if args.data_root:
        cfg.data_root = str(args.data_root)
        for split in ("train", "val", "test"):
            cfg[f"{split}_dataloader"].dataset.data_root = cfg.data_root
    if os.name == "nt":
        cfg.env_cfg.mp_cfg.mp_start_method = "spawn"
    if args.resume:
        cfg.resume = True
    if args.cfg_options:
        cfg.merge_from_dict(args.cfg_options)
    seed = cfg.randomness.seed
    work_dir = Path("work_dirs") / args.config.stem / f"seed{seed}"
    if not args.cfg_options or "work_dir" not in args.cfg_options:
        cfg.work_dir = str(args.work_dir or (work_dir if args.action == "train" else work_dir / "test"))
    if args.action == "test":
        # Runner.test() calls load_or_resume after our strict load below.
        if cfg.get("resume") or cfg.get("load_from"):
            raise ValueError("For testing, select weights only through --checkpoint")
        output = cfg.test_evaluator.get("output_dir")
        if args.pred_dir:
            output = str(args.pred_dir)
        elif output and seed != config_seed and Path(output).name == f"seed{config_seed}":
            output = str(Path(output).with_name(f"seed{seed}"))
        if output and Path(output).exists() and any(Path(output).iterdir()):
            raise FileExistsError("Use an empty prediction directory to avoid mixing test runs")
        if output:
            cfg.test_evaluator.output_dir = output

    return cfg, args.checkpoint


def main():
    args = parse_args()
    from mmengine.runner import Runner
    from mmseg.utils import register_all_modules
    from .infer import read_state_dict

    register_all_modules()
    cfg, checkpoint = prepare_config(Config.fromfile(str(args.config)), args)
    if checkpoint and not checkpoint.is_file():
        raise FileNotFoundError(f"Missing weights at {checkpoint}. Use --checkpoint to select a file.")
    runner = Runner.from_cfg(cfg)
    if args.action == "train":
        runner.train()
    else:
        state = read_state_dict(checkpoint, args.trust_checkpoint)
        runner.model.load_state_dict(state, strict=True)
        runner.test()


if __name__ == "__main__":
    main()
