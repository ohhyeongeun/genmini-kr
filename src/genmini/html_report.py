"""Zero-JS CSP-hardened HTML Model Comparison Dashboard (VAE vs GAN vs Diffusion) for genmini-kr."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from html import escape
from pathlib import Path


def render_comparison_html(
    results: Iterable[Mapping[str, object]],
    title: str = "genmini-kr — 생성모델 비교 대시보드 (VAE · GAN · Diffusion)",
) -> str:
    rows = list(results)
    max_t = max((float(r.get("train_sec", 0) or 0) for r in rows), default=1.0) or 1.0
    tr = "".join(
        f"<tr><td><b>{escape(str(r.get('model', '')))}</b></td>"
        f"<td class='mono'>{float(r.get('score', 0) or 0):.4f}</td>"
        f"<td class='mono'>{float(r.get('diversity', 0) or 0):.4f}</td>"
        "<td><span class='bar' style='width:"
        f"{float(r.get('train_sec', 0) or 0) / max_t * 140:.0f}px'></span>"
        f" <span class='mono'>{float(r.get('train_sec', 0) or 0):.2f}s</span></td></tr>"
        for r in rows
    )
    return (
        "<!doctype html><html lang='ko'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<meta http-equiv='Content-Security-Policy'"
        " content=\"default-src 'none'; style-src 'unsafe-inline'\">"
        f"<title>{escape(title)}</title><style>"
        ":root{--bg:#f4f7fb;--sf:#fff;--ink:#111827;--mute:#5b6b88;"
        "--line:#d8e1ef;--acc:#2563eb;--acc2:#06b6d4}"
        "@media(prefers-color-scheme:dark){:root{--bg:#0b1020;--sf:#121a2e;"
        "--ink:#e8eefc;--mute:#94a3c4;--line:#253456;--acc:#4f8cff;--acc2:#22d3ee}}"
        "*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);"
        "font:14px/1.55 system-ui,'Noto Sans KR',sans-serif}"
        "main{max-width:960px;margin:0 auto;padding:28px 20px 64px}"
        ".card{background:var(--sf);border:1px solid var(--line);"
        "border-radius:14px;padding:20px 24px}"
        "h1{margin:0 0 14px;font-size:21px}table{width:100%;border-collapse:collapse}"
        "th,td{padding:10px;border-bottom:1px solid var(--line);text-align:left}"
        "th{color:var(--mute);font-size:12px}"
        ".mono{font-family:ui-monospace,Consolas,monospace;font-size:12.5px}"
        ".bar{display:inline-block;height:10px;border-radius:999px;"
        "background:linear-gradient(90deg,var(--acc),var(--acc2));vertical-align:middle}"
        "</style></head><body><main><section class='card'>"
        f"<h1>{escape(title)}</h1>"
        "<table><thead><tr><th>모델</th><th>품질 지표</th>"
        "<th>다양성</th><th>학습 시간</th></tr></thead>"
        f"<tbody>{tr}</tbody></table></section></main></body></html>"
    )


def write_comparison_html(results: Iterable[Mapping[str, object]], output: str | Path) -> Path:
    p = Path(output)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(render_comparison_html(results), encoding="utf-8")
    return p
