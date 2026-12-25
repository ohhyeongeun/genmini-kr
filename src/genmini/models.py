"""세 가지 생성 모델. 모두 원하는 숫자(라벨)를 조건으로 받습니다.

공통 약속:
    losses(x, y)  → 이름별 손실. 학습 루프가 사용합니다.
    sample(y)     → 라벨 y에 맞는 이미지 (len(y), 64), 값은 -1~1
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .data import CLASSES, PIXELS


def one_hot(y: torch.Tensor) -> torch.Tensor:
    return F.one_hot(y, CLASSES).float()


class VAE(nn.Module):
    """인코더가 평균과 분산을 내고, 거기서 뽑은 z를 디코더가 이미지로 복원합니다."""

    def __init__(self, latent: int = 12, hidden: int = 256):
        super().__init__()
        self.latent = latent
        self.encoder = nn.Sequential(
            nn.Linear(PIXELS + CLASSES, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU()
        )
        self.mean = nn.Linear(hidden, latent)
        self.log_var = nn.Linear(hidden, latent)
        self.decoder = nn.Sequential(
            nn.Linear(latent + CLASSES, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, PIXELS),
        )

    def encode(self, x, y):
        h = self.encoder(torch.cat([x, one_hot(y)], 1))
        return self.mean(h), self.log_var(h)

    def decode(self, z, y):
        return torch.sigmoid(self.decoder(torch.cat([z, one_hot(y)], 1))) * 2 - 1

    def losses(self, x, y):
        mean, log_var = self.encode(x, y)
        # 재매개변수화: 무작위성을 epsilon으로 분리해야 mean, log_var로 역전파할 수 있습니다.
        z = mean + torch.exp(0.5 * log_var) * torch.randn_like(mean)
        logits = self.decoder(torch.cat([z, one_hot(y)], 1))
        target = (x + 1) / 2
        rebuild = F.binary_cross_entropy_with_logits(logits, target, reduction="none").sum(1)
        kl = -0.5 * (1 + log_var - mean.square() - log_var.exp()).sum(1)
        return {"재구성": rebuild.mean(), "KL": kl.mean()}

    @torch.no_grad()
    def sample(self, y):
        return self.decode(torch.randn(len(y), self.latent), y)


class GAN(nn.Module):
    """생성자는 판별자를 속이고, 판별자는 진짜와 가짜를 구별하며 함께 학습합니다."""

    def __init__(self, latent: int = 32, hidden: int = 256):
        super().__init__()
        self.latent = latent
        self.generator = nn.Sequential(
            nn.Linear(latent + CLASSES, hidden), nn.BatchNorm1d(hidden), nn.LeakyReLU(0.2),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.LeakyReLU(0.2),
            nn.Linear(hidden, PIXELS), nn.Tanh(),
        )
        self.discriminator = nn.Sequential(
            nn.Linear(PIXELS + CLASSES, hidden), nn.LeakyReLU(0.2), nn.Dropout(0.3),
            nn.Linear(hidden, hidden), nn.LeakyReLU(0.2), nn.Dropout(0.3),
            nn.Linear(hidden, 1),
        )

    def generate(self, y):
        return self.generator(torch.cat([torch.randn(len(y), self.latent), one_hot(y)], 1))

    def judge(self, x, y):
        return self.discriminator(torch.cat([x, one_hot(y)], 1)).squeeze(1)

    def discriminator_loss(self, x, y):
        real, fake = self.judge(x, y), self.judge(self.generate(y).detach(), y)
        # 정답을 1이 아닌 0.9로 두면 판별자가 지나치게 확신하는 것을 막습니다.
        return F.binary_cross_entropy_with_logits(
            real, torch.full_like(real, 0.9)
        ) + F.binary_cross_entropy_with_logits(fake, torch.zeros_like(fake))

    def generator_loss(self, y):
        score = self.judge(self.generate(y), y)
        return F.binary_cross_entropy_with_logits(score, torch.ones_like(score))

    @torch.no_grad()
    def sample(self, y):
        return self.generate(y)


class Diffusion(nn.Module):
    """이미지에 섞인 잡음을 맞히도록 학습하고, 순수한 잡음에서 조금씩 걷어 내며 그립니다."""

    def __init__(self, steps: int = 200, hidden: int = 256):
        super().__init__()
        self.steps = steps
        # 코사인 스케줄: 남아 있는 원본의 비율(alpha_bar)이 1에서 0으로 부드럽게 줄어듭니다.
        t = torch.linspace(0, 1, steps + 1)
        curve = torch.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2
        beta = (1 - curve[1:] / curve[:-1]).clamp(max=0.999)
        self.register_buffer("beta", beta)
        self.register_buffer("alpha_bar", torch.cumprod(1 - beta, 0))
        self.register_buffer("frequency", torch.exp(torch.linspace(0, math.log(1000), 16)))
        self.input = nn.Linear(PIXELS, hidden)
        self.condition = nn.Sequential(nn.Linear(32 + CLASSES, hidden), nn.SiLU())
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.SiLU(),
                nn.Linear(hidden, hidden),
            )
            for _ in range(4)
        )
        self.output = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, PIXELS))

    def predict_noise(self, x, t, y):
        angle = (t[:, None] / self.steps) * self.frequency
        condition = self.condition(torch.cat([angle.sin(), angle.cos(), one_hot(y)], 1))
        h = self.input(x)
        for block in self.blocks:
            h = h + block(h + condition)
        return self.output(h)

    def add_noise(self, x, t, noise):
        keep = self.alpha_bar[t][:, None]
        return keep.sqrt() * x + (1 - keep).sqrt() * noise

    def losses(self, x, y):
        t = torch.randint(0, self.steps, (len(x),))
        noise = torch.randn_like(x)
        predicted = self.predict_noise(self.add_noise(x, t, noise), t, y)
        return {"잡음 예측": F.mse_loss(predicted, noise)}

    @torch.no_grad()
    def sample(self, y, *, keep_steps: int = 0):
        """keep_steps가 있으면 (최종 이미지, 중간 과정 목록)을 돌려줍니다."""
        x = torch.randn(len(y), PIXELS)
        history = [x]
        marks = set(torch.linspace(self.steps - 1, 0, max(keep_steps, 2)).long().tolist())
        for step in reversed(range(self.steps)):
            t = torch.full((len(y),), step)
            beta, bar = self.beta[step], self.alpha_bar[step]
            previous = self.alpha_bar[step - 1] if step else torch.tensor(1.0)
            noise = self.predict_noise(x, t, y)
            clean = ((x - (1 - bar).sqrt() * noise) / bar.sqrt()).clamp(-1, 1)
            # x_t와 추정한 원본으로 한 단계 앞 이미지의 평균을 구합니다(DDPM 사후분포).
            x = (
                previous.sqrt() * beta * clean + (1 - beta).sqrt() * (1 - previous) * x
            ) / (1 - bar)
            if step:
                x = x + (beta * (1 - previous) / (1 - bar)).sqrt() * torch.randn_like(x)
            if step in marks:
                history.append(x)
        return (x, history) if keep_steps else x


MODELS = {"vae": VAE, "gan": GAN, "diffusion": Diffusion}
