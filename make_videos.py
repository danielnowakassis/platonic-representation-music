"""Video examples of the README: engraved score excerpts with the audio the encoders heard.

    python make_videos.py probe            # engrave a few test excerpts to media/probe_*.png (check measure ranges)
    python make_videos.py views            # media/views.mp4: one excerpt, its three performances (the good audio views)
    python make_videos.py retrieval        # media/retrieval.mp4: audio query -> top-3 scores through one rotation
    python make_videos.py gifs             # silent GIF previews of the videos, for the README

Scores are engraved by Verovio from the original MusicXML; audio is synthesized from the same notes with the
soundfonts of ``prep.py``. The retrieval uses the evaluation embeddings of ``music_train.py`` runs (good-view audio
JEPA and next-token score encoder, seed 0): centring and the rotation are fitted on the 2,000 validation excerpts,
exactly as in ``music_eval.py``, and queries are test excerpts.
"""

import argparse
import io
import pickle
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "prh-proof-main"))
import prep  # noqa: E402

PROC, MEDIA = ROOT / "data" / "proc", ROOT / "media"
W, FPS, WINDOW = 1280, 25, 4
INK, SEC, BG, GRID = "#191919", "#666666", "#ffffff", "#e7e7e7"
GOOD, BAD = "#257de0", "#f47230"
PERFORMANCES = {
    "orig": "the score's own instruments (MuseScore General)",
    "swap": "timbres swapped at random (TimGM6mb)",
    "piano": "everything on piano (FluidR3 Mono)",
}


class Data:
    def __init__(self):
        self.pieces = pd.read_csv(PROC / "pieces.csv")
        m = np.load(PROC / "measures.npz")
        self.start, self.end = m["start"], m["end"]
        e = np.load(PROC / f"eval_windows_w{WINDOW}.npz")
        self.rows, self.is_test = e["rows"], e["is_test"]
        with open(PROC / "scores.pkl", "rb") as f:
            self.scores = pickle.load(f)
        self._cuts = {}

    def mxl(self, pid):
        """The MusicXML file of a piece, on this machine."""
        p = self.pieces.path[pid]
        return ROOT / "data" / "raw" / p.split("/data/raw/", 1)[1]

    def first_measure(self, pid):
        """Index, in its file, of the piece's first measure (files with several movements are cut, see prep._parse)."""
        path = str(self.mxl(pid))
        if path not in self._cuts:
            from music_prh.scores import load

            p = load(path)
            self._cuts[path] = [0] + [e + 1 for e in p.ends if prep.MIN_MEASURES <= e + 1 <= len(p.body) - prep.MIN_MEASURES]
        return self._cuts[path][int(self.pieces.movement[pid])]

    def excerpt(self, i):
        """``(pid, first measure index in the file, t0, t1)`` of evaluation excerpt ``i``."""
        pid, m = (int(x) for x in self.rows[i])
        offset = m - int(self.pieces.m0[pid])
        return pid, self.first_measure(pid) + offset, float(self.start[m]), float(self.end[m + WINDOW - 1])

    def title(self, pid):
        """``Composer — set · song`` from the file's folders (standalone songs sit in a set named ``_``)."""
        rel = self.mxl(pid).relative_to(ROOT / "data" / "raw").parts[2:-1]  # after <repo>/<scores|data>/
        composer = rel[0].replace("_", " ").split(",")
        name = f"{composer[1].strip()} {composer[0]}" if len(composer) > 1 else composer[0]
        work = " · ".join(x.replace("_", " ") for x in rel[1:] if x != "_")
        return f"{name} — {work}"

    def audio(self, i, rendering, tail=0.6):
        """Waveform of excerpt ``i`` in one rendering, with a short release tail."""
        pid, _, t0, t1 = self.excerpt(i)
        p = self.scores[pid]
        n = p["notes"]
        keep = (n[:, 0] >= t0 - 1e-6) & (n[:, 0] < t1 - 1e-6)
        notes = n[keep].copy()
        notes[:, 0] -= t0
        notes[:, 1] = np.minimum(notes[:, 1], t1 - t0 - notes[:, 0])
        wave = prep.synthesize(rendering, pid, notes, p["programs"], int((t1 - t0 + tail) * prep.SR))
        fade = np.linspace(1, 0, int(tail * prep.SR))
        wave[-len(fade) :] *= fade
        return np.clip(wave * 4, -1, 1)  # prep normalizes to RMS .05; louder for listening


def engrave(data, i, width, max_h=None):
    """RGB image of excerpt ``i``'s 4 measures, engraved by Verovio on one system: ``width`` wide, at most ``max_h`` tall."""
    import resvg_py
    import verovio
    from PIL import Image

    pid, a, _, _ = data.excerpt(i)
    with zipfile.ZipFile(data.mxl(pid)) as z:
        name = next(n for n in z.namelist() if not n.startswith("META-INF") and n.endswith((".xml", ".musicxml")))
        xml = z.read(name).decode("utf-8", "replace")
    tk = verovio.toolkit()
    tk.setOptions({"breaks": "none", "scale": 45, "header": "none", "footer": "none", "adjustPageHeight": True,
                   "adjustPageWidth": True, "pageMarginLeft": 30, "pageMarginRight": 30, "pageMarginTop": 30,
                   "pageMarginBottom": 30, "mnumInterval": 1})  # fmt: skip
    tk.loadData(xml)
    tk.select({"measureRange": f"{a + 1}-{a + WINDOW}"})
    tk.redoLayout()
    svg = tk.renderToSVG(1)
    png = bytes(resvg_py.svg_to_bytes(svg_string=svg, width=width, background="white", font_family="DejaVu Serif",
                                      serif_family="DejaVu Serif", font_dirs=["/usr/share/fonts"]))
    img = Image.open(io.BytesIO(png)).convert("RGB")
    if max_h and img.height > max_h:  # a tall system (many staves) is scaled down, never cropped
        img = img.resize((round(img.width * max_h / img.height), max_h), Image.LANCZOS)
    return np.asarray(img)


def _fig_to_array(fig):
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


def _spectrogram(ax, wave):
    mel = prep._mel(wave.astype(np.float32))
    ax.imshow(mel.T, origin="lower", aspect="auto", cmap="Greys", vmin=0, vmax=255, extent=(0, len(wave) / prep.SR, 0, 64))
    ax.set_yticks([])
    ax.set_xlabel("seconds", color=SEC, fontsize=10)
    ax.tick_params(colors=SEC, labelsize=9)
    for s in ax.spines.values():
        s.set_color(GRID)


def _paste(canvas, img, x, y):
    h, w = img.shape[:2]
    h, w = min(h, canvas.shape[0] - y), min(w, canvas.shape[1] - x)
    canvas[y : y + h, x : x + w] = img[:h, :w]


def _write(path, frames, wave):
    """MP4 (H.264 + AAC) from RGB frames and a mono waveform at ``prep.SR``."""
    import soundfile as sf

    tmp = path.with_suffix(".wav")
    sf.write(tmp, wave, prep.SR)
    h, w = frames[0].shape[:2]
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS),
           "-i", "-", "-i", str(tmp), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-preset", "medium",
           "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", str(path)]  # fmt: skip
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        proc.stdin.write(np.ascontiguousarray(f).tobytes())
    proc.stdin.close()
    assert proc.wait() == 0, "ffmpeg failed"
    tmp.unlink()
    print("wrote", path, f"{len(frames) / FPS:.1f} s")


def _segment(background, box, seconds, hold=0.0):
    """Frames of ``background`` with a playhead moving across ``box`` = (x0, x1, y0, y1) over ``seconds``."""
    x0, x1, y0, y1 = box
    out = []
    n = int(round(seconds * FPS))
    for k in range(n + int(round(hold * FPS))):
        f = background.copy()
        if k < n:
            x = int(x0 + (x1 - x0) * k / max(1, n - 1))
            f[y0:y1, max(x - 1, 0) : x + 2] = (220, 40, 40)
        out.append(f)
    return out


def _panel(wave, title, subtitle, score, height, label_color=INK):
    """Background frame: title, engraved score, spectrogram; returns the image and the spectrogram's pixel box."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(W / 100, height / 100), dpi=100, facecolor=BG)
    fig.text(0.03, 1 - 34 / height, title, fontsize=17, weight="bold", color=label_color, va="top")
    fig.text(0.03, 1 - 64 / height, subtitle, fontsize=12, color=SEC, va="top")
    ax = fig.add_axes((0.04, 40 / height, 0.92, 150 / height))
    _spectrogram(ax, wave)
    img = _fig_to_array(fig)
    bb = ax.get_window_extent()
    box = (int(bb.x0), int(bb.x1), height - int(bb.y1), height - int(bb.y0))
    plt.close(fig)
    top = 90
    s = score[: max(1, box[2] - top - 10)]
    _paste(img, s, (W - s.shape[1]) // 2, top)
    return img, box


def views(args):
    """One test excerpt, its three performances in turn: what the good-view audio JEPA is trained to equate."""
    d = Data()
    i = args.excerpt if args.excerpt >= 0 else _pick_views(d)
    pid, _, t0, t1 = d.excerpt(i)
    score = engrave(d, i, W - 80, max_h=380)
    height = 720
    frames, waves = [], []
    gap = np.zeros(int(0.4 * prep.SR), dtype=np.float32)
    for k, (r, desc) in enumerate(PERFORMANCES.items(), 1):
        wave = d.audio(i, r)
        bg, box = _panel(wave, d.title(pid), f"Performance {k} of 3: {desc}. Same notes, same encoder input size.", score, height)
        frames += _segment(bg, box, len(wave) / prep.SR, hold=len(gap) / prep.SR)
        waves += [wave, gap]
    MEDIA.mkdir(exist_ok=True)
    _write(MEDIA / "views.mp4", frames, np.concatenate(waves))


def _pick_views(d):
    """A test Lieder excerpt of 6-10 s with voice and piano (readable on one system)."""
    for i in np.flatnonzero(d.is_test):
        pid, _, t0, t1 = d.excerpt(i)
        if d.pieces.corpus[pid] == "lieder" and 6 <= t1 - t0 <= 10 and len(d.scores[pid]["programs"]) == 2:
            return int(i)
    return int(np.flatnonzero(d.is_test)[0])


def _retrieval_table(d):
    """Top-3 score excerpts of every test audio excerpt, through the rotation fitted on validation pairs."""
    import torch

    from music_eval import find_runs
    from prh import features
    from prh.align import procrustes

    runs = find_runs(ROOT / "runs")
    pick = lambda mod, arm: runs[(runs.modality == mod) & (runs.arm == arm) & (runs.seed == 0)].dir.iloc[0]  # noqa: E731
    a, pa, ta = features.last_embeddings(pick("audio", "good"))
    s, ps, _ = features.last_embeddings(pick("score", "next-token"))
    assert torch.equal(pa, ps)
    va, vs = a[~ta], s[~ta]
    R = procrustes(va - va.mean(0), vs - vs.mean(0))
    q = torch.nn.functional.normalize((a[ta] - va.mean(0)) @ R, dim=1)
    k = torch.nn.functional.normalize(s[ta] - vs.mean(0), dim=1)
    sim = q @ k.T
    test_ids = pa[ta].numpy()
    top = sim.topk(3, dim=1)
    return test_ids, top.indices.numpy(), top.values.numpy(), sim.diag().numpy()


def retrieval(args):
    """Three test queries: the audio plays, then the score encoder's top 3 among 1,000 test excerpts appear."""
    d = Data()
    ids, top, val, true_sim = _retrieval_table(d)
    hit = top[:, 0] == np.arange(len(ids))
    print(f"test R@1 of this pair (seed 0): {hit.mean():.3f}")
    dur = lambda j: d.excerpt(ids[j])[3] - d.excerpt(ids[j])[2]  # noqa: E731
    corpus = lambda j: d.pieces.corpus[d.excerpt(ids[j])[0]]  # noqa: E731
    ok = [j for j in range(len(ids)) if 5 <= dur(j) <= 10]
    piece = lambda j: d.excerpt(ids[j])[0]  # noqa: E731
    used = {d.excerpt(_pick_views(d))[0]}  # three different pieces, none of them the one of views.mp4
    queries = []
    for want_hit, want_corpus in ((True, "lieder"), (True, "quartets"), (False, "lieder")):
        j = next(j for j in ok if hit[j] == want_hit and corpus(j) == want_corpus and piece(j) not in used)
        queries.append(j)
        used.add(piece(j))
    frames, waves = [], []
    gap = np.zeros(int(0.3 * prep.SR), dtype=np.float32)
    for n, j in enumerate(queries, 1):
        pid = d.excerpt(ids[j])[0]
        wave = d.audio(ids[j], "orig")
        cands = [(int(c), float(v)) for c, v in zip(top[j], val[j])]
        strip_h = 240
        strips = [engrave(d, ids[c], W - 260, max_h=strip_h) for c, _ in cands]
        height = 300 + 3 * (strip_h + 30)
        # stage 1: the query plays; stage 2: the answers appear (hold)
        import matplotlib.pyplot as plt

        # the query's spectrogram at the top; the answers appear below it
        fig = plt.figure(figsize=(W / 100, height / 100), dpi=100, facecolor=BG)
        fig.text(0.03, 1 - 34 / height, f"Query {n} of 3: which score is this audio?", fontsize=17, weight="bold", color=INK, va="top")
        fig.text(0.03, 1 - 64 / height, "Audio encoder → one rotation → score encoder, among 1,000 test excerpts of unseen works. "
                 "No network saw an audio–score pair.", fontsize=12, color=SEC, va="top")  # fmt: skip
        ax = fig.add_axes((0.04, 1 - 250 / height, 0.92, 150 / height))
        _spectrogram(ax, wave)
        base = _fig_to_array(fig)
        bb = ax.get_window_extent()
        box = (int(bb.x0), int(bb.x1), height - int(bb.y1), height - int(bb.y0))
        plt.close(fig)
        frames += _segment(base, box, len(wave) / prep.SR)
        waves.append(wave)
        reveal = base.copy()
        fig = plt.figure(figsize=(W / 100, height / 100), dpi=100, facecolor=(0, 0, 0, 0))
        y = 290
        for r, ((c, v), img) in enumerate(zip(cands, strips), 1):
            correct = c == j
            mark = "✓ the query's own score" if correct else "✗ another excerpt"
            cp = d.excerpt(ids[c])[0]
            same = " (same piece)" if cp == pid and not correct else ""
            fig.text(0.03, 1 - (y + 18) / height, f"#{r}  cosine {v:.2f}", fontsize=13, weight="bold", color=INK, va="top")
            fig.text(0.03, 1 - (y + 42) / height, mark + same, fontsize=12, color=GOOD if correct else BAD, va="top", weight="bold")
            for t, line in enumerate(_wrap(d.title(cp), 30)[:3]):
                fig.text(0.03, 1 - (y + 66 + 16 * t) / height, line, fontsize=10, color=SEC, va="top")
            y += strip_h + 30
        if j not in top[j]:
            fig.text(0.03, 1 - (height - 24) / height, f"The query's own score is not in the top 3 (cosine {true_sim[j]:.2f}).",
                     fontsize=11, color=SEC, va="top")  # fmt: skip
        overlay = _fig_to_array(fig)
        plt.close(fig)
        mask = (overlay != 255).any(-1)
        reveal[mask] = overlay[mask]
        y = 290
        for img in strips:
            _paste(reveal, img, 240 + (W - 260 - img.shape[1]) // 2, y)
            y += strip_h + 30
        hold = 5.0
        frames += [reveal] * int(hold * FPS)
        waves.append(np.zeros(int(hold * prep.SR), dtype=np.float32))
    MEDIA.mkdir(exist_ok=True)
    _write(MEDIA / "retrieval.mp4", frames, np.concatenate(waves))


def _wrap(text, n):
    import textwrap

    return textwrap.wrap(text, n)


def probe(args):
    from PIL import Image

    d = Data()
    MEDIA.mkdir(exist_ok=True)
    for i in [_pick_views(d), *np.flatnonzero(d.is_test)[[5, 300, 700]]]:
        img = engrave(d, int(i), W - 80, max_h=380)
        pid, a, t0, t1 = d.excerpt(int(i))
        Image.fromarray(img).save(MEDIA / f"probe_{int(i)}.png")
        print(i, d.title(pid), f"measures {a + 1}-{a + WINDOW} of the file, {t1 - t0:.1f} s, image {img.shape}")
        print("   first notes:", d.scores[pid]["notes"][(d.scores[pid]["notes"][:, 0] >= t0)][:6, 2].astype(int).tolist())


def gifs(args):
    for name in ("views", "retrieval"):
        src, dst = MEDIA / f"{name}.mp4", MEDIA / f"{name}.gif"
        vf = "fps=8,scale=720:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=none"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-vf", vf, str(dst)], check=True)
        print("wrote", dst, f"{dst.stat().st_size / 1e6:.1f} MB")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["probe", "views", "retrieval", "gifs"])
    p.add_argument("--excerpt", type=int, default=-1, help="views: evaluation excerpt index (default: picked)")
    args = p.parse_args()
    globals()[args.cmd](args)


if __name__ == "__main__":
    main()
