"""`atriacore_predict` 命令行入口。"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("必须为正整数")
    return number


def _step_size(value: str) -> float:
    number = float(value)
    if not 0 < number <= 1:
        raise argparse.ArgumentTypeError("必须位于 (0, 1] 区间")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="atriacore_predict",
        description="使用论文 fold-4 AtriaCore 模型分割 LGE-MRI 双心房腔。",
    )
    parser.add_argument("-i", "--input", type=Path, required=True)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu", "mps"),
        default="auto",
    )
    parser.add_argument("--disable-tta", action="store_true")
    parser.add_argument("--step-size", type=_step_size, default=0.5)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--save-probabilities", action="store_true")
    parser.add_argument("--num-processes-preprocessing", type=_positive_int, default=3)
    parser.add_argument("--num-processes-export", type=_positive_int, default=3)
    parser.add_argument("--verbose", action="store_true")
    return parser


def _predict(*args, **kwargs):
    from atriacore.inference import predict

    return predict(*args, **kwargs)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        _predict(
            args.input,
            args.output,
            weights_path=args.weights,
            cache_dir=args.cache_dir,
            device=args.device,
            use_mirroring=not args.disable_tta,
            tile_step_size=args.step_size,
            overwrite=args.overwrite,
            save_probabilities=args.save_probabilities,
            num_processes_preprocessing=args.num_processes_preprocessing,
            num_processes_export=args.num_processes_export,
            verbose=args.verbose,
        )
    except (OSError, RuntimeError, ValueError) as error:
        print(f"atriacore_predict: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["build_parser", "main"]
