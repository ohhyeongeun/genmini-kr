"""이미지 묶음과 HTML 비교 보고서."""

from __future__ import annotations

import base64
import io
from html import escape
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .data import CLASSES, SIDE, Digits
from .evaluation import Score
from .models import VAE, Diffusion

NAMES = {"vae": "VAE", "gan": "GAN", "diffusion": "확산 모델"}
NOTES = {
    "vae": "그럴듯한 평균에 가깝게 그려 숫자는 또렷이 읽히지만 흐리고 서로 비슷해지기 쉽습니다.",
    "gan": "한 번의 계산으로 빠르게 그립니다. 두 신경망의 균형이 깨지면 학습이 불안정해집니다.",
    "diffusion": "잡음을 여러 번 걷어 내며 그리므로 학습은 안정적이지만 생성이 느립니다.",
}
STYLE = """
:root{--bg:#fff;--ink:#191919;--mute:#666;--line:#e3e3e3;--a:#257de0;--b:#f47230}
@media(prefers-color-scheme:dark){:root{--bg:#191919;--ink:#efefef;--mute:#a5a5a5;
--line:#3a3a3a;--a:#338ced;--b:#e76624}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.6 "Malgun Gothic","Apple SD Gothic Neo","Noto Sans KR",sans-serif}
main{max-width:980px;margin:auto;padding:32px 20px 64px}h1{font-size:26px;margin:0}
h2{font-size:19px;margin:40px 0 8px}h3{font-size:15px;margin:0 0 6px}p{margin:6px 0}
.mute{color:var(--mute)}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));
gap:24px 32px;margin-top:16px}img{width:100%;image-rendering:pixelated;display:block;
border-radius:4px}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;
font-variant-numeric:tabular-nums}th,td{text-align:right;padding:8px 0 8px 16px;
border-bottom:1px solid var(--line);white-space:nowrap}th:first-child,td:first-child{
text-align:left;padding-left:0}th{color:var(--mute);font-weight:400}svg{width:100%;height:auto}
.key{display:inline-block;width:14px;height:3px;margin:0 6px 3px 0;vertical-align:middle}
.key+span{margin-right:16px}
"""


def tile(images: torch.Tensor, columns: int, scale: int = 6, gap: int = 1) -> Image.Image:
    """64픽셀 이미지들을 바둑판으로 이어 붙입니다."""
    pixels = ((images.clamp(-1, 1) + 1) * 127.5).round().byte().numpy().reshape(-1, SIDE, SIDE)
    rows = -(-len(pixels) // columns)
    cell = SIDE + gap
    sheet = np.full((rows * cell - gap, columns * cell - gap), 90, dtype=np.uint8)
    for i, image in enumerate(pixels):
        y, x = i // columns * cell, i % columns * cell
        sheet[y : y + SIDE, x : x + SIDE] = image
    return Image.fromarray(sheet).resize(
        (sheet.shape[1] * scale, sheet.shape[0] * scale), Image.Resampling.NEAREST
    )


def duration(seconds: float) -> str:
    return f"{seconds:.2f}초" if seconds >= 0.01 else "0.01초 미만"


def _img(image: Image.Image, alt: str) -> str:
    buffer = io.BytesIO()
    image.save(buffer, "PNG", optimize=True)
    data = base64.b64encode(buffer.getvalue()).decode()
    return f"<img src='data:image/png;base64,{data}' alt='{escape(alt)}'>"


def _curves(curves: dict[str, list[float]]) -> str:
    width, height, left, bottom = 320, 150, 38, 20
    top = max(max(v) for v in curves.values()) or 1.0
    length = max(len(v) for v in curves.values())
    lines, legend = "", ""
    for color, (name, values) in zip("ab", curves.items(), strict=False):
        points = " ".join(
            f"{left + i / max(1, length - 1) * (width - left - 4):.1f},"
            f"{6 + (1 - v / top) * (height - bottom - 6):.1f}"
            for i, v in enumerate(values)
        )
        lines += (
            f"<polyline points='{points}' fill=none stroke='var(--{color})' stroke-width=2 "
            "stroke-linejoin=round />"
        )
        legend += f"<i class=key style='background:var(--{color})'></i><span>{name}</span>"
    base = height - bottom
    axis = (
        f"<line x1={left} x2={width} y1={base} y2={base} stroke='var(--line)' />"
        f"<g fill='var(--mute)' font-size=11><text x={left - 6} y=12 text-anchor=end>{top:.3g}"
        f"</text><text x={left - 6} y={base} text-anchor=end>0</text>"
        f"<text x={left} y={height - 4}>1</text>"
        f"<text x={width} y={height - 4} text-anchor=end>에폭 {length}</text></g>"
    )
    return (
        f"<svg viewBox='0 0 {width} {height}' role=img aria-label='손실 변화'>{axis}{lines}</svg>"
        f"<p class=mute>{legend}</p>"
    )


@torch.no_grad()
def interpolation(model: VAE, digits: Digits, digit: int = 3, steps: int = 10) -> torch.Tensor:
    """같은 숫자의 진짜 이미지 두 장 사이를 잠재 공간에서 천천히 이동합니다."""
    pair = digits.test_x[digits.test_y == digit][:2]
    label = torch.full((2,), digit)
    start, end = model.encode(pair, label)[0]
    mix = torch.linspace(0, 1, steps)[:, None]
    return model.decode(start * (1 - mix) + end * mix, torch.full((steps,), digit))


def write(models: dict, histories: dict, scores: dict[str, Score], digits: Digits,
          output: Path) -> Path:
    torch.manual_seed(7)
    labels = torch.arange(CLASSES * 5) % CLASSES
    by_class = [digits.test_x[digits.test_y == c] for c in range(CLASSES)]
    real = torch.stack([by_class[c][n] for n in range(5) for c in range(CLASSES)])
    grids = {"real": real} | {name: model.sample(labels) for name, model in models.items()}
    titles = {"real": "진짜 손글씨"} | NAMES
    samples = "".join(
        f"<div><h3>{titles[k]}</h3>{_img(tile(v, CLASSES), f'{titles[k]} 숫자 0~9')}</div>"
        for k, v in grids.items()
    )

    def row(name, s: Score, history=None):
        learned = f"{history['seconds']:.0f}초" if history else "-"
        made = duration(s.seconds) if history else "-"
        size = f"{history['parameters']:,}" if history else "-"
        return (
            f"<tr><td>{name}</td><td>{s.accuracy:.1%}</td><td>{s.distance:.2f}</td>"
            f"<td>{s.diversity:.2f}</td><td>{s.copies:.1%}</td><td>{learned}</td><td>{made}</td>"
            f"<td>{size}</td></tr>"
        )

    table = row("진짜 (평가용)", scores["real"]) + "".join(
        row(NAMES[k], scores[k], histories[k]) for k in models
    )
    details = "".join(
        f"<div><h3>{NAMES[k]}</h3>{_curves(histories[k]['curves'])}<p>{NOTES[k]}</p></div>"
        for k in models
    )
    extra = ""
    diffusion = models.get("diffusion")
    if isinstance(diffusion, Diffusion):
        _, history = diffusion.sample(torch.arange(6), keep_steps=9)
        frames = torch.stack(history, 1).reshape(-1, SIDE * SIDE)
        extra += (
            "<div><h3>확산 모델: 잡음에서 숫자로</h3>"
            + _img(tile(frames, len(history)), "왼쪽 잡음이 오른쪽으로 갈수록 숫자가 되는 과정")
            + "<p class=mute>왼쪽에서 오른쪽으로 잡음을 걷어 냅니다. 숫자 0~5.</p></div>"
        )
    vae = models.get("vae")
    if isinstance(vae, VAE):
        frames = torch.cat([interpolation(vae, digits, d) for d in (3, 4, 7)])
        extra += (
            "<div><h3>VAE: 두 글씨체 사이</h3>"
            + _img(tile(frames, 10), "같은 숫자의 두 글씨체 사이가 부드럽게 변하는 모습")
            + "<p class=mute>양 끝은 진짜 이미지를 복원한 것이고, 가운데는 "
            "잠재 공간의 중간 지점입니다.</p></div>"
        )
    html = (
        "<!DOCTYPE html><html lang=ko><head><meta charset=utf-8>"
        "<meta name=viewport content='width=device-width,initial-scale=1'>"
        f"<title>생성 모델 비교</title><style>{STYLE}</style></head><body><main>"
        "<h1>생성 모델 비교</h1><p class=mute>같은 손글씨 숫자로 학습한 모델들이 새로 그린 "
        f"이미지입니다.</p><div class=grid>{samples}</div><h2>숫자로 비교</h2>"
        "<div class=scroll><table><tr><th></th><th>정확도</th><th>분포 거리</th><th>다양성</th>"
        f"<th>복사 비율</th><th>학습</th><th>1,000장 생성</th><th>파라미터</th></tr>{table}</table>"
        "</div><p class=mute>정확도: 별도의 분류기가 요청한 숫자로 읽은 비율. 분포 거리: 진짜 "
        "이미지와의 프레셰 거리로 작을수록 좋음. 다양성: 같은 숫자끼리의 차이로 진짜가 1. 복사 "
        "비율: 학습 이미지와 거의 같은 비율로, 진짜 이미지도 약 1%입니다. 학습 한 번의 결과이므로 "
        "작은 차이로 우열을 정하지 마세요.</p>"
        f"<h2>학습 과정</h2><div class=grid>{details}</div>"
        f"{'<h2>들여다보기</h2><div class=grid>' + extra + '</div>' if extra else ''}"
        "</main></body></html>"
    )
    path = output / "report.html"
    path.write_text(html, encoding="utf-8")
    return path
