"""Alignment between separately trained audio and score encoders; pairs are used here only.

    python music_eval.py align [--runs runs]     # every audio run x every score run: per-epoch table, final table
    python music_eval.py rho   [--runs runs]     # scene-explained fraction (Thm. 3) of each run's last checkpoint

``align`` follows ``prh-proof-main/evaluate.py align``: centring, the rotation (Procrustes) and the whitening are fit
on the 2,000 validation excerpts, and the 1,000 test excerpts are scored: mutual 10-NN (no fit), audio->score R@1/R@5
through one rotation (chance .001), and the same after whitening each side. The audio side is in the role of the
image; the score side in the role of the text.

``rho`` embeds every evaluation excerpt under each of its observations (three performances, four editions), whitens the
top-``k`` principal directions and measures the share of the embedding the excerpt itself explains.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "prh-proof-main"))
from prh import features, metrics  # noqa: E402


def _arm(h):
    if h.get("objective") == "ntp":
        return "next-token"
    q = float(h.get("good_views", 0))
    arm = "good" if q == 1 else "bad" if q == 0 else f"good{q:g}"
    return arm + ("-notrim" if [float(x) for x in h.get("gscale", [0.5, 1])] == [1.0, 1.0] else "")


def find_runs(root, smoke=False):
    """One row per run directory with validation embeddings: its arm, modality, seed and path."""
    rows = []
    for hp in Path(root).rglob("hparams.yaml"):
        d = hp.parent
        if not any(d.glob("embeddings/validation_epoch=*")):
            continue
        h = yaml.safe_load(hp.read_text()) or {}
        h = h.get("hparams", h)
        if "modality" not in h:
            continue
        rows.append({"modality": h["modality"], "arm": _arm(h), "seed": int(h.get("seed", 0)), "window": int(h.get("window", 4)),
                     "steps": int(h.get("steps", -1)), "dir": str(d)})  # fmt: skip
    df = pd.DataFrame(rows)
    if len(df):
        df = df[(df.steps < 0) | smoke].sort_values(["modality", "arm", "seed", "dir"]).drop_duplicates(["modality", "arm", "seed", "window"], keep="last")
    return df


def _corpus_of_rows(w):
    """Corpus (lieder, quartets, orchestral) of each evaluation excerpt, indexed by pair id."""
    import numpy as np

    rows = np.load(ROOT / "data" / "proc" / f"eval_windows_w{w}.npz")["rows"]
    return pd.read_csv(ROOT / "data" / "proc" / "pieces.csv").corpus.values[rows[:, 0]]


def align(args):
    runs = find_runs(args.runs, args.smoke)
    print(runs[["modality", "arm", "seed", "dir"]].to_string(index=False))
    emb = {r.dir: features.load_embeddings(r.dir, args.key) for r in runs.itertuples()}
    rows = []
    for a in runs[runs.modality == "audio"].itertuples():
        for s in runs[(runs.modality == "score") & (runs.window == a.window)].itertuples():
            ea, es = emb[a.dir], emb[s.dir]
            corpus = _corpus_of_rows(a.window)
            for epoch in sorted(ea.keys() & es.keys()):
                (xa, pa, ta), (xs, ps, _) = ea[epoch], es[epoch]
                assert torch.equal(pa, ps), "the two sides were embedded on different excerpts"
                for subset in ("all", "lieder", "quartets"):
                    keep = torch.ones(len(pa), dtype=torch.bool) if subset == "all" else torch.as_tensor(corpus[pa.numpy()] == subset)
                    m = metrics.alignment(xa[keep], xs[keep], ta[keep])
                    rows.append({"subset": subset, "n_test": int(ta[keep].sum()), "audio": a.arm, "score": s.arm,
                                 "seed_a": a.seed, "seed_s": s.seed, "epoch": epoch, **m})
    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "alignment_epochs.csv", index=False)
    last = df[df.epoch == df.groupby(["subset", "audio", "score", "seed_a", "seed_s"]).epoch.transform("max")]
    init = df[df.epoch == 0].groupby("subset")[["n_test", "mknn", "R@1", "R@5"]].mean()
    tab = last.groupby(["subset", "audio", "score"])[["mknn", "R@1", "R@5", "wR@1", "cos"]].agg(["mean", "std", "count"])
    last.to_csv(out / "alignment_final.csv", index=False)
    pd.set_option("display.width", 200)
    print("\nlast validated epoch (mean, std over seed pairs):")
    print(tab.round(4).to_string())
    print("\nrandom initialization (epoch 0, mean over all pairs of runs):")
    print(init.round(4).to_string())
    print("chance: mknn ~10/n_test, R@1 1/n_test")


@torch.no_grad()
def rho(args):
    import numpy as np

    import music_train as mt
    from prh.models import _checkpoint

    corpus = mt.Corpus()
    tok = mt._Tok(corpus.meta)
    out = []
    for r in find_runs(args.runs, args.smoke).itertuples():
        hp = yaml.safe_load((Path(r.dir) / "hparams.yaml").read_text())
        hp = hp.get("hparams", hp)
        a = mt.parse_args([f"--{k.replace('_', '-')}={v}" for k, v in hp.items() if k in ("modality", "objective", "window", "arch", "width", "max_len")])
        ck = sorted(Path(r.dir).glob("checkpoints/*.ckpt"))
        if not ck:
            continue
        sd = _checkpoint(ck[-1])["state_dict"]
        if a.objective == "ntp":
            net = mt.score_backbone(tok.pad_token_id, corpus.meta["vocab"], causal=True, arch=a.arch)
            net.load_state_dict({k[len("backbone.") :]: v for k, v in sd.items() if k.startswith("backbone.")})
        else:
            net = mt.audio_backbone(a) if a.modality == "audio" else mt.score_backbone(tok.pad_token_id, corpus.meta["vocab"], arch=a.arch)
            net.load_state_dict({k[len("model.backbone.") :]: v for k, v in sd.items() if k.startswith("model.backbone.")})
        net = net.cuda().eval()
        rows, is_test = mt.eval_rows(corpus, a.window)
        names = mt.EDITIONS if a.modality == "score" else mt.RENDERINGS
        view = mt.AudioView(a.width) if a.modality == "audio" else mt.TextView(tok, max_len=a.max_len)
        key = mt.KEY[a.modality]
        embs = []
        for name in names:
            xs = []
            for i in range(0, len(rows), 256):
                batch = []
                for piece, m in rows[i : i + 256]:
                    obs = corpus.score(m, a.window, name) if a.modality == "score" else corpus.audio(piece, m, a.window, name)
                    batch.append(view({key: obs})[key])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    xs.append(net(torch.stack(batch).cuda()).float().cpu())
            embs.append(torch.cat(xs))
        f = torch.stack(embs, 1).double()  # [excerpts, observations, d]
        row = {"modality": a.modality, "arm": r.arm, "seed": r.seed}
        for k in args.k:
            w = metrics.whiten_top(f.reshape(-1, f.shape[-1]), k).reshape(f.shape[0], f.shape[1], k)
            row[f"rho@{k}"] = metrics.scene_explained(w)
        # how well each observation retrieves the evaluation one: invariance to the modality's own nuisance
        for j, name in enumerate(names[1:], 1):
            row[f"R@1 {name}->{names[0]}"] = metrics.recall(f[:, j] - f[:, j].mean(0), f[:, 0] - f[:, 0].mean(0), ks=(1,))[0]
        out.append(row)
        print(row, flush=True)
    df = pd.DataFrame(out)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    df.to_csv(Path(args.out) / "rho.csv", index=False)
    print(df.groupby(["modality", "arm"]).mean(numeric_only=True).round(3).to_string())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["align", "rho"])
    p.add_argument("--runs", default=str(ROOT / "runs"))
    p.add_argument("--out", default=str(ROOT / "results"))
    p.add_argument("--key", default="embedding", choices=["embedding", "proj"])
    p.add_argument("--smoke", action="store_true", help="also runs capped by --steps")
    p.add_argument("--k", type=int, nargs="+", default=[32, 128])
    args = p.parse_args()
    {"align": align, "rho": rho}[args.cmd](args)


if __name__ == "__main__":
    main()
