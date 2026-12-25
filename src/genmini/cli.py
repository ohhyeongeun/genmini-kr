from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import torch

from . import __version__, data, report, training
from .evaluation import Evaluator
from .models import MODELS


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("1 이상이어야 합니다")
    return value


def _digits(text: str) -> str:
    if not (text.isascii() and text.isdigit() and len(text) <= 40):
        raise argparse.ArgumentTypeError("0~9로 된 40자리 이하 숫자여야 합니다")
    return text


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="genmini", description="VAE, GAN, 확산 모델을 학습하고 비교합니다"
    )
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    compare = commands.add_parser("compare", help="모델들을 학습하고 비교 보고서 생성")
    compare.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    compare.add_argument("--epochs", type=_positive, help="학습 횟수(기본: 모델별 권장값)")
    compare.add_argument("--seed", type=int, default=0)
    compare.add_argument("-o", "--output", type=Path, default=Path("genmini-output"))
    draw = commands.add_parser("draw", help="학습한 모델로 원하는 숫자 그리기")
    draw.add_argument("digits", type=_digits, help="예: 20251225")
    draw.add_argument("--model", type=Path, default=Path("genmini-output/gan.pt"))
    draw.add_argument("--rows", type=_positive, default=4)
    draw.add_argument("--seed", type=int)
    draw.add_argument("-o", "--output", type=Path, default=Path("digits.png"))
    return parser


def _compare(args) -> None:
    args.output.mkdir(parents=True, exist_ok=True)
    digits = data.load()
    evaluator = Evaluator(digits)
    models, histories = {}, {}
    scores = {"real": evaluator.score(digits.test_x, digits.test_y)}
    for name in dict.fromkeys(args.models):
        print(f"{report.NAMES[name]} 학습 중", flush=True)
        models[name], histories[name] = training.train(
            name, digits, epochs=args.epochs, seed=args.seed, log=lambda t: print(t, flush=True)
        )
        training.save(args.output / f"{name}.pt", name, models[name], histories[name])
        scores[name] = evaluator.score_model(models[name])
    results = {k: v.as_dict() for k, v in scores.items()}
    (args.output / "scores.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    path = report.write(models, histories, scores, digits, args.output)
    print()
    for name in models:
        s = scores[name]
        print(
            f"{report.NAMES[name]}: 정확도 {s.accuracy:.1%}, 분포 거리 {s.distance:.2f}, "
            f"다양성 {s.diversity:.2f}, 1,000장 생성 {report.duration(s.seconds)}"
        )
    print(f"\n보고서: {path.resolve()}")


def _draw(args) -> None:
    model, _ = training.load(args.model)
    if args.seed is not None:
        torch.manual_seed(args.seed)
    labels = torch.tensor([int(c) for c in args.digits]).repeat(args.rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report.tile(model.sample(labels), len(args.digits), scale=10).save(args.output, "PNG")
    print(f"저장: {args.output.resolve()}")


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args = _parser().parse_args(argv)
    try:
        _compare(args) if args.command == "compare" else _draw(args)
    except FileNotFoundError as error:
        print(f"오류: 파일이 없습니다: {error.filename}. 먼저 `genmini compare`를 실행하세요.",
              file=sys.stderr)
        return 1
    except (OSError, pickle.UnpicklingError, KeyError, TypeError, RuntimeError) as error:
        print(f"오류: {error}", file=sys.stderr)
        return 1
    return 0
