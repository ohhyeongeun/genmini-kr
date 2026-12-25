"""scikit-learn에 들어 있는 8×8 손글씨 숫자 1,797장. 내려받을 필요가 없습니다."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

SIDE = 8
PIXELS = SIDE * SIDE
CLASSES = 10


@dataclass(frozen=True)
class Digits:
    """픽셀 값은 -1(검정)~1(흰색)입니다. test는 학습에 쓰지 않고 평가에만 씁니다."""

    train_x: torch.Tensor
    train_y: torch.Tensor
    test_x: torch.Tensor
    test_y: torch.Tensor


def load() -> Digits:
    raw = load_digits()
    images = raw.data / 8.0 - 1.0  # 원래 값은 0~16입니다.
    train_x, test_x, train_y, test_y = train_test_split(
        images, raw.target, test_size=0.3, random_state=0, stratify=raw.target
    )
    return Digits(
        torch.tensor(train_x, dtype=torch.float32),
        torch.tensor(train_y, dtype=torch.long),
        torch.tensor(test_x, dtype=torch.float32),
        torch.tensor(test_y, dtype=torch.long),
    )
