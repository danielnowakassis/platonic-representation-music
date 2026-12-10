"""Figures of the README, drawn as SVG from results/*.csv (standard library only).

    python3 make_figures.py      # writes figs/alignment.svg, figs/nuisance.svg, figs/curves.svg

Colour encodes how an encoder was trained, the same in every figure: good views blue, bad views orange,
next-token prediction aqua. Each SVG carries its own dark-mode colours (prefers-color-scheme).
"""

import csv
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES, OUT = ROOT / "results", ROOT / "figs"
COLOR = {"good": ("#257de0", "#338ced"), "bad": ("#f47230", "#e76624"), "next-token": ("#00b894", "#00a888")}
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"


def _rows(name):
    with open(RES / name) as f:
        return list(csv.DictReader(f))


def _style():
    light = "".join(f".c-{k.replace('-', '')}{{fill:{v[0]}}}.s-{k.replace('-', '')}{{stroke:{v[0]}}}" for k, v in COLOR.items())
    dark = "".join(f".c-{k.replace('-', '')}{{fill:{v[1]}}}.s-{k.replace('-', '')}{{stroke:{v[1]}}}" for k, v in COLOR.items())
    return (
        "<style>"
        f"text{{font-family:{FONT};fill:#191919}}.sec{{fill:#666666}}.bg{{fill:#ffffff}}.grid{{stroke:#e7e7e7}}"
        ".axis{{stroke:#666666}}.ref{{stroke:#666666}}.gap{{stroke:#ffffff}}" + light +
        "@media (prefers-color-scheme: dark){"
        "text{fill:#efefef}.sec{fill:#9c9c9c}.bg{fill:#191919}.grid{stroke:#303030}.axis{stroke:#9c9c9c}"
        ".ref{stroke:#9c9c9c}.gap{stroke:#191919}" + dark + "}"
        "</style>"
    ).replace("{{", "{").replace("}}", "}")


def _svg(w, h, body, title):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" '
            f'aria-label="{title}">{_style()}<rect class="bg" width="{w}" height="{h}" rx="8"/>{body}</svg>\n')  # fmt: skip


def _bar(x, y0, w, h, cls):
    """A bar with 4px rounded data end, anchored square on the baseline ``y0``."""
    r = min(4, h, w / 2)
    return (f'<path class="{cls}" d="M{x:.1f},{y0:.1f} V{y0 - h + r:.1f} Q{x:.1f},{y0 - h:.1f} {x + r:.1f},{y0 - h:.1f} '
            f'H{x + w - r:.1f} Q{x + w:.1f},{y0 - h:.1f} {x + w:.1f},{y0 - h + r:.1f} V{y0:.1f} Z"/>')  # fmt: skip


def _axis_y(x0, x1, y0, ph, vmax, ticks, fmt):
    out = []
    for t in ticks:
        y = y0 - t / vmax * ph
        out.append(f'<line class="grid" x1="{x0}" x2="{x1}" y1="{y:.1f}" y2="{y:.1f}" stroke-width="1"/>')
        out.append(f'<text class="sec" x="{x0 - 8}" y="{y + 4:.1f}" font-size="12" text-anchor="end">{fmt(t)}</text>')
    return "".join(out)


def alignment():
    """R@1 of audio -> score retrieval for every pair of arms, with the random-initialization floor."""
    rows = [r for r in _rows("alignment_final.csv") if r["subset"] == "all"]
    v = defaultdict(list)
    for r in rows:
        v[(r["audio"], r["score"])].append(float(r["R@1"]))
    floor = st.mean(float(r["R@1"]) for r in _rows("alignment_epochs.csv") if r["subset"] == "all" and r["epoch"] == "0")
    W, H, x0, x1, y0, top = 640, 380, 64, 620, 300, 96
    vmax, ph = 0.35, y0 - top
    groups = [("bad", "bad-view JEPA"), ("good", "good-view JEPA"), ("next-token", "next-token prediction")]
    body = [
        '<text x="24" y="34" font-size="17" font-weight="600">Audio → score retrieval, 1,000 held-out excerpts</text>',
        f'<text class="sec" x="24" y="56" font-size="13">R@1 through one rotation; mean of 9 seed pairs. Dashed: random weights ({floor:.3f}). Chance .001.</text>'.replace("(0.", "(."),
        _axis_y(x0, x1, y0, ph, vmax, [0, 0.1, 0.2, 0.3], lambda t: f"{t:.1f}".lstrip("0") if t else "0"),
    ]
    # legend: audio encoder
    lx = 24
    body.append(f'<text class="sec" x="{lx}" y="80" font-size="12">Audio encoder:</text>')
    for k, name, dx in (("good", "good views (other renderings)", 112), ("bad", "bad views (crops of one)", 330)):
        body.append(f'<rect class="c-{k}" x="{lx + dx}" y="70" width="12" height="12" rx="2"/>'
                    f'<text x="{lx + dx + 18}" y="80" font-size="12">{name}</text>')  # fmt: skip
    gw = (x1 - x0) / 3
    bw = 56
    for i, (sk, sname) in enumerate(groups):
        cx = x0 + gw * (i + 0.5)
        for j, ak in enumerate(("bad", "good")):
            m = st.mean(v[(ak, sk)])
            x = cx - bw - 1 + j * (bw + 2)  # 2px surface gap between adjacent bars
            h = m / vmax * ph
            body.append(_bar(x, y0, bw, h, f"c-{ak}"))
            body.append(f'<text x="{x + bw / 2:.1f}" y="{y0 - h - 6:.1f}" font-size="12" text-anchor="middle">{m:.3f}'.replace(">0.", ">.") + "</text>")
        body.append(f'<text x="{cx:.1f}" y="{y0 + 20}" font-size="13" text-anchor="middle">{sname}</text>')
    yf = y0 - floor / vmax * ph
    body.append(f'<line class="ref" x1="{x0}" x2="{x1}" y1="{yf:.1f}" y2="{yf:.1f}" stroke-width="1.5" stroke-dasharray="4 4"/>')
    body.append(f'<line class="axis" x1="{x0}" x2="{x1}" y1="{y0}" y2="{y0}" stroke-width="1"/>')
    body.append(f'<text class="sec" x="{(x0 + x1) / 2}" y="{y0 + 44}" font-size="12" text-anchor="middle">Score encoder</text>')
    body.append(f'<text class="sec" x="24" y="{H - 12}" font-size="11">Audio is synthesized from the scores (three soundfonts); see Caveats.</text>')
    return _svg(W, H, "".join(body), "Audio to score retrieval R@1 by training of each encoder")


def nuisance():
    """Scene-explained fraction rho (Thm. 3) of each encoder, k = 32."""
    rows = _rows("rho.csv")
    v = defaultdict(list)
    for r in rows:
        v[(r["modality"], r["arm"])].append(float(r["rho@32"]))
    items = [("audio", "bad"), ("audio", "good"), ("score", "bad"), ("score", "good"), ("score", "next-token")]
    W, H, x0, x1, top = 640, 300, 210, 590, 84
    bh, gap = 26, 10
    body = [
        '<text x="24" y="34" font-size="17" font-weight="600">Share of the embedding the excerpt explains (ρ)</text>',
        '<text class="sec" x="24" y="56" font-size="13">Thm. 3: the rest encodes the modality’s own nuisance. Top 32 directions, 3 seeds.</text>',
    ]
    for t in (0, 0.25, 0.5, 0.75, 1.0):
        x = x0 + t * (x1 - x0)
        body.append(f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="{top - 6}" y2="{top + 5 * (bh + gap) + 6}" stroke-width="1"/>')
        body.append(f'<text class="sec" x="{x:.1f}" y="{top + 5 * (bh + gap) + 22}" font-size="12" text-anchor="middle">{t:g}</text>')
    names = {"bad": "bad views", "good": "good views", "next-token": "next-token"}
    for i, (mod, arm) in enumerate(items):
        y = top + i * (bh + gap) + (8 if mod == "score" else 0)
        m = st.mean(v[(mod, arm)])
        w = m * (x1 - x0)
        r = 4
        body.append(f'<path class="c-{arm.replace("-", "")}" d="M{x0},{y} H{x0 + w - r:.1f} Q{x0 + w:.1f},{y} {x0 + w:.1f},{y + r} '
                    f'V{y + bh - r} Q{x0 + w:.1f},{y + bh} {x0 + w - r:.1f},{y + bh} H{x0} Z"/>')  # fmt: skip
        body.append(f'<text x="{x0 - 10}" y="{y + 17}" font-size="13" text-anchor="end">{mod} · {names[arm]}</text>')
        body.append(f'<text x="{x0 + w + 6:.1f}" y="{y + 17}" font-size="12">{m:.2f}'.replace(">0.", ">.") + "</text>")
    return _svg(W, H, "".join(body), "Scene-explained fraction rho of each encoder")


def curves():
    """R@1 over training: the good-view audio JEPA against each score encoder (seed means)."""
    rows = [r for r in _rows("alignment_epochs.csv") if r["subset"] == "all" and r["audio"] == "good"]
    v = defaultdict(lambda: defaultdict(list))
    for r in rows:
        v[r["score"]][int(r["epoch"])].append(float(r["R@1"]))
    W, H, x0, x1, y0, top = 640, 360, 64, 510, 300, 80
    vmax, ph, emax = 0.35, y0 - top, 200
    body = [
        '<text x="24" y="34" font-size="17" font-weight="600">Alignment during training, good-view audio JEPA</text>',
        '<text class="sec" x="24" y="56" font-size="13">R@1 against each score encoder; line: mean of 9 seed pairs, band: range.</text>',
        _axis_y(x0, x1, y0, ph, vmax, [0, 0.1, 0.2, 0.3], lambda t: f"{t:.1f}".lstrip("0") if t else "0"),
    ]
    X = lambda e: x0 + e / emax * (x1 - x0)  # noqa: E731
    Y = lambda r: y0 - r / vmax * ph  # noqa: E731
    label = {"next-token": "next-token", "good": "good views", "bad": "bad views"}
    ends = []
    for sk in ("bad", "good", "next-token"):
        ep = sorted(v[sk])
        mean = [st.mean(v[sk][e]) for e in ep]
        lo, hi = [min(v[sk][e]) for e in ep], [max(v[sk][e]) for e in ep]
        band = " ".join(f"{X(e):.1f},{Y(h):.1f}" for e, h in zip(ep, hi)) + " " + " ".join(f"{X(e):.1f},{Y(l):.1f}" for e, l in zip(ep[::-1], lo[::-1]))
        cls = sk.replace("-", "")
        body.append(f'<polygon class="c-{cls}" fill-opacity="0.18" points="{band}"/>')
        body.append(f'<polyline class="s-{cls}" fill="none" stroke-width="2" stroke-linejoin="round" points="{" ".join(f"{X(e):.1f},{Y(m):.1f}" for e, m in zip(ep, mean))}"/>')
        ends.append((Y(mean[-1]), sk, mean[-1]))
    ends.sort()
    last = -99
    for y, sk, m in ends:  # direct labels at the line ends, kept apart
        y = max(y, last + 16)
        last = y
        body.append(f'<text x="{x1 + 8}" y="{y + 4:.1f}" font-size="12">{label[sk]} {m:.3f}'.replace(" 0.", " .") + "</text>")
    for e in (0, 50, 100, 150, 200):
        body.append(f'<text class="sec" x="{X(e):.1f}" y="{y0 + 18}" font-size="12" text-anchor="middle">{e}</text>')
    body.append(f'<line class="axis" x1="{x0}" x2="{x1}" y1="{y0}" y2="{y0}" stroke-width="1"/>')
    body.append(f'<text class="sec" x="{(x0 + x1) / 2}" y="{y0 + 40}" font-size="12" text-anchor="middle">epoch (0 = random weights; 100 steps of 256 excerpts per epoch)</text>')
    return _svg(W, H, "".join(body), "R@1 over training epochs for each score encoder")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name, fn in (("alignment", alignment), ("nuisance", nuisance), ("curves", curves)):
        (OUT / f"{name}.svg").write_text(fn())
        print("wrote", OUT / f"{name}.svg")
