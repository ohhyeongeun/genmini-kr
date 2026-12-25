"""생성 품질을 숫자로 비교합니다. 기준은 학습에 쓰지 않은 진짜 이미지입니다."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
from sklearn.svm import SVC

from .data import CLASSES, Digits


@dataclass(frozen=True)
class Score:
    accuracy: float  # 요청한 숫자로 읽히는 비율
    distance: float  # 진짜 이미지 분포와의 프레셰 거리 (작을수록 비슷함)
    diversity: float  # 같은 숫자끼리 얼마나 다른지 (진짜 = 1)
    copies: float  # 학습 이미지를 거의 그대로 베낀 비율
    seconds: float = 0.0  # 생성 시간

    def as_dict(self) -> dict:
        return asdict(self)


def frechet(a: np.ndarray, b: np.ndarray) -> float:
    """두 이미지 묶음을 정규분포로 보고 거리를 잽니다. FID와 같은 식을 픽셀에 적용합니다."""
    cov_a, cov_b = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    # tr((A B)^1/2)는 대칭 행렬 A^1/2 B A^1/2의 고윳값으로 안정적으로 구합니다.
    values, vectors = np.linalg.eigh(cov_a)
    root = (vectors * np.sqrt(values.clip(0))) @ vectors.T
    cross = np.sqrt(np.linalg.eigvalsh(root @ cov_b @ root).clip(0)).sum()
    gap = ((a.mean(0) - b.mean(0)) ** 2).sum()
    return float(max(0.0, gap + np.trace(cov_a) + np.trace(cov_b) - 2 * cross))


def _spread(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean([x[y == c].var(axis=0).sum() for c in range(CLASSES)]))


def _nearest(x: np.ndarray, reference: np.ndarray) -> np.ndarray:
    squared = (x**2).sum(1)[:, None] + (reference**2).sum(1) - 2 * x @ reference.T
    return np.sqrt(squared.clip(0).min(1))


class Evaluator:
    def __init__(self, digits: Digits):
        self.train_x, self.test_x = digits.train_x.numpy(), digits.test_x.numpy()
        self.test_y = digits.test_y.numpy()
        self.classifier = SVC(gamma=0.02, C=10).fit(self.train_x, digits.train_y.numpy())
        # 처음 보는 진짜 이미지도 1%는 이만큼 가까우므로, 이보다 가까우면 복사로 봅니다.
        self.copy_limit = float(np.quantile(_nearest(self.test_x, self.train_x), 0.01))
        self.real_spread = _spread(self.test_x, self.test_y)

    def score(self, images: torch.Tensor, labels: torch.Tensor, seconds: float = 0.0) -> Score:
        x, y = images.numpy().astype(np.float64), labels.numpy()
        return Score(
            accuracy=float((self.classifier.predict(x) == y).mean()),
            distance=frechet(x, self.test_x),
            diversity=_spread(x, y) / self.real_spread,
            copies=float((_nearest(x, self.train_x) < self.copy_limit).mean()),
            seconds=seconds,
        )

    def score_model(self, model, *, count: int = 1000, seed: int = 1234) -> Score:
        torch.manual_seed(seed)
        labels = torch.arange(count) % CLASSES
        started = time.perf_counter()
        images = model.sample(labels)
        return self.score(images, labels, time.perf_counter() - started)
