from __future__ import annotations

import copy
import time
from pathlib import Path

import torch
from torch import nn

from .data import Digits
from .models import GAN, MODELS

EPOCHS = {"vae": 200, "gan": 300, "diffusion": 200}
BATCH = 128


def parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def train(name: str, digits: Digits, *, epochs: int | None = None, seed: int = 0, log=None):
    """(모델, 기록)을 돌려줍니다. 같은 컴퓨터에서 seed가 같으면 결과도 같습니다."""
    torch.manual_seed(seed)
    model = MODELS[name]()
    epochs = epochs or EPOCHS[name]
    # 최근 가중치의 이동 평균을 쓰면 마지막 배치에 따라 품질이 흔들리지 않습니다.
    average = copy.deepcopy(model).eval().requires_grad_(False)
    step = _gan_step(model) if isinstance(model, GAN) else _simple_step(model)
    curves: dict[str, list[float]] = {}
    started = time.perf_counter()
    updates = 0
    for epoch in range(1, epochs + 1):
        totals: dict[str, float] = {}
        order = torch.randperm(len(digits.train_x))
        batches = [b for b in order.split(BATCH) if len(b) > 1]
        for batch in batches:
            for key, value in step(digits.train_x[batch], digits.train_y[batch]).items():
                totals[key] = totals.get(key, 0.0) + value
            updates += 1
            _update_average(average, model, min(0.995, updates / (updates + 10)))
        for key, value in totals.items():
            curves.setdefault(key, []).append(value / len(batches))
        if log and (epoch % max(1, epochs // 5) == 0):
            text = ", ".join(f"{k} {v[-1]:.3f}" for k, v in curves.items())
            log(f"  {name} {epoch}/{epochs}  {text}")
    history = {
        "epochs": epochs, "seed": seed, "seconds": time.perf_counter() - started,
        "parameters": parameters(model), "curves": curves,
    }
    return average, history


def _simple_step(model):
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    def step(x, y):
        losses = model.losses(x, y)
        optimizer.zero_grad()
        sum(losses.values()).backward()
        optimizer.step()
        return {k: v.item() for k, v in losses.items()}

    return step


def _gan_step(model: GAN):
    options = {"lr": 2e-4, "betas": (0.5, 0.999)}
    d_optimizer = torch.optim.Adam(model.discriminator.parameters(), **options)
    g_optimizer = torch.optim.Adam(model.generator.parameters(), **options)

    def step(x, y):
        d_loss = model.discriminator_loss(x, y)
        d_optimizer.zero_grad()
        d_loss.backward()
        d_optimizer.step()
        g_loss = model.generator_loss(y)
        g_optimizer.zero_grad()
        g_loss.backward()
        g_optimizer.step()
        return {"판별자": d_loss.item(), "생성자": g_loss.item()}

    return step


@torch.no_grad()
def _update_average(average, model, decay: float) -> None:
    torch._foreach_lerp_(list(average.parameters()), list(model.parameters()), 1 - decay)
    for a, b in zip(average.buffers(), model.buffers(), strict=True):
        a.copy_(b)


def save(path: Path, name: str, model: nn.Module, history: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"name": name, "weights": model.state_dict(), "history": history}, path)


def load(path: Path):
    # weights_only: 모델 파일에 숨은 코드가 실행되지 않게 합니다.
    saved = torch.load(path, weights_only=True)
    model = MODELS[saved["name"]]()
    model.load_state_dict(saved["weights"])
    return model.eval(), saved["history"]
