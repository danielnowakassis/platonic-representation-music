"""Build the paired score/audio dataset from the OpenScore corpora, in three stages.

    python prep.py scores     # parse every .mxl: LMX tokens per measure, note events; split movements and pieces
    python prep.py bpe        # learn BPE on the training measures, write the token arrays
    python prep.py render     # synthesize every piece with each rendering (soundfont + instrumentation), as log-mel

Everything lands in ``data/proc``. A *piece* is one movement or song (the world state); files that hold several
movements are cut at their final barlines. Train, validation and test pieces never share a work (a song cycle, a
quartet), so no test piece has a sibling movement in training.
"""

import argparse
import hashlib
import multiprocessing as mp
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW, PROC = ROOT / "data" / "raw", ROOT / "data" / "proc"
MAX_SECONDS = 240.0  # per piece: the first four minutes (disk), which covers most songs whole
MIN_SECONDS, MIN_MEASURES = 30.0, 12

SR, HOP, N_FFT, N_MELS = 16000, 400, 1024, 64  # 40 frames per second
SOUNDFONTS = {  # copied into data/soundfonts (MuseScore General, FluidR3 Mono, TimGM6mb; all freely licensed)
    "msgeneral": ROOT / "data/soundfonts/MuseScore_General.sf3",
    "fluidr3": ROOT / "data/soundfonts/FluidR3Mono_GM.sf3",
    "timgm": ROOT / "data/soundfonts/TimGM6mb.sf2",
}
#: name -> (soundfont, instrumentation). ``score``: the instruments the score names; ``piano``: every part on a piano;
#: ``swap``: every part on a timbre drawn once per piece from SWAP_POOL. Three performances of the same notes.
RENDERINGS = {
    "orig": ("msgeneral", "score"),
    "swap": ("timgm", "swap"),
    "piano": ("fluidr3", "piano"),
}
SWAP_POOL = [6, 11, 19, 21, 24, 46, 48, 52, 60, 68, 71, 73]  # harpsichord, vibraphone, organ, accordion, guitar, harp, ...


def _files():
    out = []
    for corpus, sub in (("lieder", "Lieder/scores"), ("quartets", "StringQuartets/scores"), ("orchestral", "Hauptstimme/data")):
        for f in sorted((RAW / sub).rglob("*.mxl")):
            if f.name.endswith("_melody.mxl"):
                continue
            rel = f.relative_to(RAW / sub).parts
            out.append((corpus, rel[0], "/".join(rel[:2]) if len(rel) > 2 and rel[1] != "_" else "/".join(rel[:-1]), str(f)))
    return out


def _parse(job):
    corpus, composer, work, path = job
    from music_prh.scores import load

    warnings.simplefilter("ignore")
    try:
        p = load(path)
    except Exception as e:  # scores LMX cannot write (too many parts, TAB clefs, ...) are listed, not hidden
        return {"path": path, "error": f"{type(e).__name__}: {e}"[:200]}, []
    cuts = [0] + [e + 1 for e in p.ends if MIN_MEASURES <= e + 1 <= len(p.body) - MIN_MEASURES] + [len(p.body)]
    pieces = []
    for mv, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
        t0 = p.start[a]
        while b > a and p.start[b] - t0 > MAX_SECONDS:  # keep whole measures within the cap
            b = a + int(np.searchsorted(p.start[a : b + 1] - t0, MAX_SECONDS, side="right")) - 1
        if b - a < MIN_MEASURES or p.start[b] - t0 < MIN_SECONDS:
            continue
        keep = (p.notes[:, 0] >= t0 - 1e-6) & (p.notes[:, 0] < p.start[b] - 1e-6)
        notes = p.notes[keep].copy()
        notes[:, 0] -= t0
        notes[:, 1] = np.minimum(notes[:, 1], p.start[b] - t0 - notes[:, 0])  # nothing rings past the cut
        if len(notes) < 20:
            continue
        pieces.append(
            {
                "corpus": corpus, "composer": composer, "work": f"{corpus}/{work}", "path": path, "movement": mv,
                "body": p.body[a:b], "ctx": p.ctx[a:b], "start": (p.start[a : b + 1] - t0).astype(np.float32),
                "notes": notes.astype(np.float32), "programs": p.programs,
            }
        )  # fmt: skip
    return {"path": path, "error": "" if pieces else "too short"}, pieces


def _split(work):
    h = int(hashlib.md5(work.encode()).hexdigest(), 16) % 100
    return "test" if h < 15 else "val" if h < 30 else "train"


def scores(args):
    PROC.mkdir(parents=True, exist_ok=True)
    jobs = _files()
    with mp.Pool(args.workers) as pool:
        results = pool.map(_parse, jobs, chunksize=4)
    log = pd.DataFrame([r for r, _ in results])
    log.to_csv(PROC / "parse_log.csv", index=False)
    pieces = [p for _, ps in results for p in ps]
    for i, p in enumerate(pieces):
        p["pid"], p["split"] = i, _split(p["work"])
    with open(PROC / "scores.pkl", "wb") as f:
        pickle.dump(pieces, f)
    df = pd.DataFrame([{k: p[k] for k in ("pid", "corpus", "composer", "work", "split", "movement")}
                       | {"measures": len(p["body"]), "seconds": float(p["start"][-1]), "notes": len(p["notes"]),
                          "tokens": sum(map(len, p["body"])), "parts": len(p["programs"])} for p in pieces])  # fmt: skip
    print(f"{len(jobs)} files, {int((log.error != '').sum())} without a usable piece:")
    print(log[log.error != ""].assign(corpus=lambda d: d.path.str.extract(r"raw/(\w+)/")[0]).groupby("corpus").error
          .agg(lambda e: e.str.split(":").str[0].value_counts().to_dict()).to_string())  # fmt: skip
    g = df.groupby(["corpus", "split"]).agg(pieces=("pid", "size"), works=("work", "nunique"), hours=("seconds", lambda s: s.sum() / 3600),
                                            measures=("measures", "sum"), tok_per_measure=("tokens", "sum"))  # fmt: skip
    g["tok_per_measure"] = g.tok_per_measure / g.measures
    print(g.round(1).to_string())
    print(f"total: {len(df)} pieces, {df.seconds.sum() / 3600:.1f} h, sec/measure median {(df.seconds / df.measures).median():.2f}")


def bpe(args):
    """Learn BPE on the training pieces' measures (a measure is one "word"), then write every array of the dataset.

    ``tokens_{body,ctx}.npy`` hold the BPE ids of all measures end to end, ``measures.npz`` their offsets and times,
    ``pieces.csv`` one row per piece with its first measure row ``m0`` and first mel frame ``f0``.
    """
    import json

    from music_prh.scores import TOKENIZER

    with open(PROC / "scores.pkl", "rb") as f:
        pieces = pickle.load(f)
    words = lambda ids: TOKENIZER.ids_to_tokens(ids)  # noqa: E731
    train = [p for p in pieces if p["split"] == "train"]
    corpus = [words(m) for p in train for m in p["body"]] + [words(m) for p in train for m in p["ctx"][::4]]
    TOKENIZER.train_bpe(corpus, vocab_size=args.vocab)
    TOKENIZER.save_pretrained(PROC / "tokenizer")
    out, rows, m0, f0 = {}, [], 0, 0
    for kind in ("body", "ctx"):
        flat = [words(m) for p in pieces for m in p[kind]]
        ids = [i for chunk in range(0, len(flat), 20000) for i in TOKENIZER.bpe.encode_batch(flat[chunk : chunk + 20000])]
        out[f"{kind}_off"] = np.concatenate([[0], np.cumsum([len(i) for i in ids])]).astype(np.int64)
        np.save(PROC / f"tokens_{kind}.npy", np.concatenate(ids).astype(np.uint16))
        raw = sum(len(m) for m in flat)
        print(f"{kind}: {raw / len(flat):.0f} LMX tokens per measure -> {out[kind + '_off'][-1] / len(flat):.0f} BPE ids")
    for p in pieces:
        n, frames = len(p["body"]), int(np.ceil((float(p["start"][-1]) + 0.5) * SR / HOP))
        rows.append({k: p[k] for k in ("pid", "corpus", "composer", "work", "split", "movement", "path")}
                    | {"m0": m0, "measures": n, "f0": f0, "frames": frames, "seconds": float(p["start"][-1])})  # fmt: skip
        m0, f0 = m0 + n, f0 + frames
    out["start"] = np.concatenate([p["start"][:-1] for p in pieces]).astype(np.float32)  # within the piece, seconds
    out["end"] = np.concatenate([p["start"][1:] for p in pieces]).astype(np.float32)
    np.savez(PROC / "measures.npz", **out)
    pd.DataFrame(rows).to_csv(PROC / "pieces.csv", index=False)
    meta = {"vocab": TOKENIZER.vocab_size, "pad": TOKENIZER.pad_id, "cls": TOKENIZER.bos_id, "sep": TOKENIZER.eos_id,
            "mask": TOKENIZER.mask_id, "sr": SR, "hop": HOP, "n_mels": N_MELS, "frames": f0, "db": list(DB_RANGE)}  # fmt: skip
    (PROC / "meta.json").write_text(json.dumps(meta, indent=1))
    print(meta)


DB_RANGE = (-60.0, 20.0)  # log-mel power in dB, stored as uint8 over this range
TARGET_RMS = 0.05  # every rendering of a piece is normalized to one loudness: level is not what the views share
_SYNTH = {}


def _mel_filters():
    """HTK mel filterbank ``[n_fft // 2 + 1, N_MELS]`` from 30 Hz to Nyquist (torchaudio's default shape)."""
    import torch

    mel = lambda f: 2595 * np.log10(1 + f / 700)  # noqa: E731
    pts = 700 * (10 ** (np.linspace(mel(30.0), mel(SR / 2), N_MELS + 2) / 2595) - 1)
    freqs = np.linspace(0, SR / 2, N_FFT // 2 + 1)
    lo, ce, hi = pts[:-2], pts[1:-1], pts[2:]
    fb = np.maximum(0, np.minimum((freqs[:, None] - lo) / (ce - lo), (hi - freqs[:, None]) / (hi - ce)))
    return torch.tensor(fb, dtype=torch.float32)


def _mel(wave):
    """Log-mel ``[frames, N_MELS]`` uint8 of a mono waveform at ``SR``."""
    import torch

    if "fb" not in _SYNTH:
        torch.set_num_threads(1)
        _SYNTH["fb"], _SYNTH["win"] = _mel_filters(), torch.hann_window(N_FFT)
    x = torch.from_numpy(wave)
    spec = torch.stft(x, N_FFT, HOP, window=_SYNTH["win"], center=True, return_complex=True).abs().pow(2)
    db = 10 * (spec.T @ _SYNTH["fb"]).clamp_min(1e-10).log10()
    lo, hi = DB_RANGE
    return ((db - lo) / (hi - lo)).clamp(0, 1).mul(255).round().to(torch.uint8).numpy()


def _render(job):
    """One piece under one rendering: TinySoundFont offline at ``SR``, loudness-normalized, then log-mel."""
    name, pid, notes, programs, frames = job
    return pid, _mel(synthesize(name, pid, notes, programs, frames * HOP))[:frames]


def synthesize(name, pid, notes, programs, total):
    """``total`` samples at ``SR`` of ``notes`` (rows: onset s, duration s, pitch, velocity, part) in one rendering."""
    import tinysoundfont

    font, mode = RENDERINGS[name]
    if name not in _SYNTH:  # one synthesizer per worker and rendering
        synth = tinysoundfont.Synth(samplerate=SR)
        _SYNTH[name] = (synth, synth.sfload(str(SOUNDFONTS[font])))
    synth, sfid = _SYNTH[name]
    synth.sounds_off()
    if mode == "piano":
        programs = [0] * len(programs)
    elif mode == "swap":
        programs = np.random.default_rng(pid).choice(SWAP_POOL, len(programs)).tolist()
    chan = [k if k < 9 else k + 1 for k in range(len(programs))]  # channel 9 is the General MIDI drum kit
    for c, prog in zip(chan, programs):
        synth.program_select(c, sfid, 0, int(prog))
    on = np.round(notes[:, 0] * SR).astype(np.int64)
    off = np.maximum(on + int(0.03 * SR), np.round((notes[:, 0] + notes[:, 1]) * SR).astype(np.int64) - int(0.01 * SR))
    events = sorted(  # at one instant, releases come before attacks so a repeated note sounds again
        [(int(t), 0, chan[int(k)], int(p), 0) for t, p, k in zip(off, notes[:, 2], notes[:, 4])]
        + [(int(t), 1, chan[int(k)], int(p), int(v)) for t, p, v, k in zip(on, notes[:, 2], notes[:, 3], notes[:, 4])]
    )
    now, chunks = 0, []
    for t, is_on, c, pitch, vel in events:
        t = min(t, total)
        if t > now:
            chunks.append(np.frombuffer(synth.generate(t - now), dtype=np.float32).copy())
            now = t
        synth.noteon(c, pitch, vel) if is_on else synth.noteoff(c, pitch)
    if total > now:
        chunks.append(np.frombuffer(synth.generate(total - now), dtype=np.float32).copy())
    wave = np.concatenate(chunks).reshape(-1, 2).mean(1)
    wave *= TARGET_RMS / max(1e-6, float(np.sqrt((wave**2).mean())))
    return wave.astype(np.float32)


def render(args):
    import json

    with open(PROC / "scores.pkl", "rb") as f:
        pieces = pickle.load(f)
    df, meta = pd.read_csv(PROC / "pieces.csv"), json.loads((PROC / "meta.json").read_text())
    meta["db"] = list(DB_RANGE)
    (PROC / "meta.json").write_text(json.dumps(meta, indent=1))
    for name in args.renderings:
        path = PROC / f"mel_{name}.npy"
        mel = np.lib.format.open_memmap(path.with_suffix(".tmp.npy"), mode="w+", dtype=np.uint8, shape=(meta["frames"], N_MELS))
        jobs = [(name, p["pid"], p["notes"], p["programs"], int(df.frames[p["pid"]])) for p in pieces]
        if args.limit:
            jobs = jobs[:: max(1, len(jobs) // args.limit)][: args.limit]
        jobs.sort(key=lambda j: -j[4])  # longest first: an even load across workers
        with mp.Pool(args.workers, maxtasksperchild=50) as pool:
            for done, (pid, x) in enumerate(pool.imap_unordered(_render, jobs, chunksize=1)):
                f0 = int(df.f0[pid])
                mel[f0 : f0 + len(x)] = x
                if (done + 1) % 200 == 0:
                    print(f"{name}: {done + 1}/{len(jobs)}", flush=True)
        mel.flush()
        del mel
        if not args.limit:
            path.with_suffix(".tmp.npy").rename(path)
        x = np.load(path if not args.limit else path.with_suffix(".tmp.npy"), mmap_mode="r")
        sample = np.concatenate([x[int(df.f0[j[1]]) : int(df.f0[j[1]]) + int(df.frames[j[1]])] for j in jobs[:50]])
        print(f"{name}: {len(jobs)} pieces, level p1/p50/p99 {np.percentile(sample, [1, 50, 99]).round().tolist()}, "
              f"zero {np.mean(sample == 0):.3f}, full {np.mean(sample == 255):.4f}", flush=True)  # fmt: skip


def views(args):
    """Score observations of the same measures, as BPE ids per (measure, part) segment, for good score views.

    ``ctx`` restates key, metre and clefs (the evaluation view); ``body`` is the measure as written; ``plain`` drops
    the engraving (stems, beams, voice and staff numbers), which decides how a measure looks, not how it sounds.
    Writes ``segments.npz``: for each variant the flat ids and segment offsets, the first segment of each measure row,
    and the instrument token id of each segment.
    """
    from mxltok import MXLTokenizer
    from mxltok.categories import filter_tokens

    tok = MXLTokenizer.from_pretrained(PROC / "tokenizer")
    with open(PROC / "scores.pkl", "rb") as f:
        pieces = pickle.load(f)
    base = tok._vocab if hasattr(tok, "_vocab") else tok.vocab
    words = lambda ids: [base[i] for i in ids]  # noqa: E731  (scores.pkl holds base-vocabulary ids)
    segs = {"ctx": [], "body": []}
    inst = []
    for p in pieces:
        for kind in ("ctx", "body"):
            for m in p[kind]:
                w = words(m)
                cur = None
                for t in w:
                    if t == "part:start":
                        cur = []
                    elif t == "part:end":
                        segs[kind].append(cur[1:])  # cur[0] is the instrument token
                        if kind == "ctx":
                            inst.append(tok.token_to_id(cur[0]))
                        cur = None
                    elif cur is not None:
                        cur.append(t)
    # first segment of each measure row: parts are constant within a piece
    starts, s = [], 0
    for p in pieces:
        for _ in p["body"]:
            starts.append(s)
            s += len(p["programs"])
    assert s == len(segs["ctx"]) == len(segs["body"]) == len(inst), (s, len(segs["ctx"]), len(segs["body"]), len(inst))
    segs["plain"] = [filter_tokens(x, {"stem", "beam", "voice", "staff"}) for x in segs["ctx"]]
    out = {"seg0": np.array(starts + [s], dtype=np.int64), "inst": np.array(inst, dtype=np.int32)}
    for kind, xs in segs.items():
        ids = []
        for c in range(0, len(xs), 20000):
            ids += tok.bpe.encode_batch(xs[c : c + 20000])
        out[f"{kind}_off"] = np.concatenate([[0], np.cumsum([len(i) for i in ids])]).astype(np.int64)
        out[f"{kind}_ids"] = np.concatenate([np.array(i, dtype=np.uint16) for i in ids])
        print(f"{kind}: {sum(map(len, xs)) / len(xs):.1f} LMX tokens -> {out[kind + '_off'][-1] / len(xs):.1f} BPE ids per segment")
    out["special"] = np.array([tok.token_to_id(t) for t in ("measure", "part:start", "part:end")], dtype=np.int32)
    np.savez(PROC / "segments.npz", **out)
    parts = np.array([len(p["programs"]) for p in pieces])
    print(f"{len(inst)} segments over {len(starts)} measures; parts per piece: {np.bincount(parts).tolist()}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["scores", "bpe", "render", "views"])
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--vocab", type=int, default=4096, help="bpe: vocabulary size")
    p.add_argument("--renderings", nargs="+", default=list(RENDERINGS), choices=list(RENDERINGS))
    p.add_argument("--limit", type=int, default=0, help="render: only this many pieces (smoke test)")
    args = p.parse_args()
    globals()[args.stage](args)


if __name__ == "__main__":
    main()
