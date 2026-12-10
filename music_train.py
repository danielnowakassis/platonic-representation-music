"""Train one arm of the music PRH experiment: a score JEPA, an audio JEPA, or next-token prediction on scores.

The world state is an excerpt: ``--window`` consecutive measures of one piece. Each modality observes it in its own way
and never sees the other:

* **score**: the LMX tokens (BPE ids) of the excerpt. Its observations are editions of the same measures:
  ``ctx`` (key, metre and clefs restated), ``body`` (as engraved), ``plain`` (no stems, beams, voice or staff numbers)
  and ``pf`` (``ctx`` read part by part instead of measure by measure).
* **audio**: the log-mel spectrogram of the excerpt, time-resized to a fixed width. Its observations are three
  performances of the same notes: other soundfonts and instrumentations (``orig``, ``swap``, ``piano``).

Good views draw a different observation per view; bad views corrupt one (``ctx``, ``orig``). Both are then trimmed and
masked the same way, so the arms differ only in what the views are drawn from (paper, Sec. 2.3). Everything else,
the objective (stable-pretraining's ``LeJEPA``), the BERT-S / ViT-S backbones, the optimizer and the schedule, is the
recipe of ``prh-proof-main/train.py``.

    python music_train.py --modality score --good-views     # good-view score JEPA
    python music_train.py --modality score                  # bad-view score JEPA (masked spans of one edition)
    python music_train.py --modality score --objective ntp  # next-token prediction on the same excerpts
    python music_train.py --modality audio --good-views     # good-view audio JEPA (other performances)
    python music_train.py --modality audio                  # bad-view audio JEPA (crops of one performance)

Every run validates on the same fixed excerpts of held-out works (``data/proc/eval_windows.npy``: non-test rows fit
the rotation, test rows are scored); ``music_eval.py`` pairs the runs.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import stable_pretraining as spt
import timm
import torch
import torch.nn.functional as F
from stable_pretraining.data import transforms
from stable_pretraining.methods.lejepa import LeJEPA

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "prh-proof-main"))
from prh import forward  # noqa: E402
from prh.data import EpochSampler  # noqa: E402
from prh.models import ARCH, TextEncoder  # noqa: E402
from prh.views import TextView  # noqa: E402

PROC = ROOT / "data" / "proc"
RENDERINGS = ("orig", "swap", "piano")
EDITIONS = ("ctx", "body", "plain", "pf")
KEY = {"score": "text", "audio": "audio"}  # batch key per modality (prh.views.TextView reads "text")


# --------------------------------------------------------------------------- data


class Corpus:
    """Memory-mapped arrays of ``data/proc``, opened lazily in each worker."""

    def __init__(self):
        self.pieces = pd.read_csv(PROC / "pieces.csv")
        self.meta = json.loads((PROC / "meta.json").read_text())
        m = np.load(PROC / "measures.npz")
        self.start, self.end = m["start"], m["end"]
        self._seg = self._mel = None

    @property
    def seg(self):
        if self._seg is None:
            self._seg = dict(np.load(PROC / "segments.npz"))
        return self._seg

    def mel(self, name):
        if self._mel is None:
            self._mel = {r: np.load(PROC / f"mel_{r}.npy", mmap_mode="r") for r in RENDERINGS}
        return self._mel[name]

    def windows(self, split, w):
        """``(piece row, first measure row)`` of every excerpt of ``w`` measures in ``split``."""
        out = []
        for r in self.pieces[self.pieces.split == split].itertuples():
            out += [(r.Index, m) for m in range(r.m0, r.m0 + r.measures - w + 1)]
        return np.array(out, dtype=np.int64)

    def score(self, m, w, edition):
        """BPE ids of measures ``m .. m + w - 1`` in one edition (``pf``: the ``ctx`` segments, part by part)."""
        s = self.seg
        measure, start, end = s["special"].tolist()
        kind = "ctx" if edition == "pf" else edition
        ids, off = s[f"{kind}_ids"], s[f"{kind}_off"]
        a, b = s["seg0"][m], s["seg0"][m + 1]
        parts = b - a
        seg = lambda k: ids[off[k] : off[k + 1]].tolist()  # noqa: E731
        out = []
        if edition == "pf":
            for p in range(parts):
                out += [start, int(s["inst"][a + p])]
                for i in range(w):
                    out += [measure, *seg(s["seg0"][m + i] + p)]
                out.append(end)
        else:
            for i in range(w):
                out.append(measure)
                for p in range(parts):
                    k = s["seg0"][m + i] + p
                    out += [start, int(s["inst"][k]), *seg(k), end]
        return torch.tensor(out, dtype=torch.long)

    def audio(self, piece, m, w, rendering):
        """Log-mel frames ``[T, n_mels]`` (uint8) of measures ``m .. m + w - 1`` in one rendering."""
        fps = self.meta["sr"] / self.meta["hop"]
        f0 = int(self.pieces.f0[piece])
        a = f0 + int(np.floor(self.start[m] * fps))
        b = f0 + max(int(np.ceil(self.end[m + w - 1] * fps)), int(np.floor(self.start[m] * fps)) + 4)
        return torch.from_numpy(np.ascontiguousarray(self.mel(rendering)[a:b]))


class Excerpts(torch.utils.data.Dataset):
    """Excerpts of ``w`` measures, as ``(observation, pair_id, is_test)``.

    In training (``rows`` None) item ``i`` is the ``i``-th excerpt of the training works; with ``good`` the observation
    is the list of all its observations (each view draws one, as with the captions of an image), else the single
    evaluation observation. In validation (``rows`` given) item ``i`` is the evaluation observation of ``rows[i]``.
    """

    def __init__(self, corpus, modality, w, good=0.0, rows=None, is_test=None):
        self.c, self.modality, self.w, self.good = corpus, modality, w, good
        self.rows = corpus.windows("train", w) if rows is None else rows
        self.train = rows is None
        self.is_test = np.zeros(len(self.rows), dtype=bool) if is_test is None else is_test

    def __len__(self):
        return len(self.rows)

    def _obs(self, piece, m, which):
        if self.modality == "score":
            return self.c.score(m, self.w, which)
        return self.c.audio(piece, m, self.w, which)

    def __getitem__(self, i):
        piece, m = self.rows[i]
        names = EDITIONS if self.modality == "score" else RENDERINGS
        if self.train and self.good and torch.rand(()).item() < self.good:
            x = [self._obs(piece, m, n) for n in names]
        else:
            x = self._obs(piece, m, names[0])
        return x, i, bool(self.is_test[i])


class AudioView(transforms.Transform):
    """The audio counterpart of ``RandomResizedCrop`` plus masking, on a log-mel excerpt.

    Draws one performance from a list (good views), keeps a random contiguous fraction ``scale`` of its frames,
    resizes it in time to ``width`` frames and replaces each 16-frame block by the mean level with probability
    ``mask_ratio``. With ``scale=(1, 1)`` and no masking it is the deterministic evaluation view.
    """

    MEAN, STD = 0.5, 0.3  # of log-mel / 255 over the three renderings (medians 0.25 to 0.64), to centre the input

    def __init__(self, width=256, scale=(1.0, 1.0), mask_ratio=0.0):
        super().__init__()
        self.width, self.scale, self.mask_ratio = width, scale, mask_ratio

    def __call__(self, x):
        a = x["audio"]
        if isinstance(a, list):
            a = a[torch.randint(len(a), ()).item()]
        t = len(a)
        lo, hi = self.scale
        keep = max(4, round(t * (lo + (hi - lo) * torch.rand(()).item())))
        s = torch.randint(t - keep + 1, ()).item() if keep < t else 0
        a = a[s : s + keep].float().T[None] / 255  # [1, n_mels, frames]
        a = F.interpolate(a, size=self.width, mode="linear", align_corners=False)
        a = (a - self.MEAN) / self.STD
        if self.mask_ratio:
            blocks = torch.rand(self.width // 16) < self.mask_ratio
            a = a.masked_fill(blocks.repeat_interleave(16)[None, None], 0.0)
        x["audio"] = a  # [1, n_mels, width]: a one-channel image
        return x


class _Tok:
    """The special ids :class:`prh.views.TextView` reads, for the BPE vocabulary of the scores."""

    def __init__(self, meta):
        self.cls_token_id, self.sep_token_id = meta["cls"], meta["sep"]
        self.mask_token_id, self.pad_token_id = meta["mask"], meta["pad"]


def view_transforms(args, tok):
    """``(train, eval)`` transforms of the arm, with the paper's 2 global + 6 local views."""
    g, l = args.views
    if args.modality == "audio":
        views = [AudioView(args.width, args.gscale, args.mask) for _ in range(g)]
        views += [AudioView(args.width * 3 // 8, args.lscale, args.mask) for _ in range(l)]
        return transforms.MultiViewTransform(views), AudioView(args.width)
    if args.objective == "ntp":
        return TextView(tok, max_len=args.max_len), TextView(tok, max_len=args.max_len)
    views = [TextView(tok, args.gscale, args.mask, args.max_len) for _ in range(g)]
    views += [TextView(tok, args.lscale, args.mask, args.max_len // 2) for _ in range(l)]
    return transforms.MultiViewTransform(views), TextView(tok, max_len=args.max_len)


def eval_rows(corpus, w, n_val=2000, n_test=1000, seed=0):
    """Fixed evaluation excerpts of held-out works, non-overlapping, spread over pieces; shared by every run."""
    path = PROC / f"eval_windows_w{w}.npz"
    if path.exists():
        e = np.load(path)
        return e["rows"], e["is_test"]
    rng = np.random.default_rng(seed)
    rows, flags = [], []
    for split, n in (("val", n_val), ("test", n_test)):
        cand = corpus.windows(split, w)
        cand = cand[(cand[:, 1] - corpus.pieces.m0.values[cand[:, 0]]) % w == 0]  # non-overlapping within a piece
        pick = rng.choice(len(cand), min(n, len(cand)), replace=False)
        rows.append(cand[np.sort(pick)])
        flags.append(np.full(len(pick), split == "test"))
    rows, flags = np.concatenate(rows), np.concatenate(flags)
    np.savez(path, rows=rows, is_test=flags)
    return rows, flags


# --------------------------------------------------------------------------- networks


def audio_backbone(args):
    """ViT of the arm's size on one-channel log-mel images ``[1, n_mels, width]``, CLS-pooled (as LeJEPA's)."""
    return timm.create_model(
        f"vit_{args.arch}_patch16_224",
        img_size=(64, args.width),
        in_chans=1,
        num_classes=0,
        dynamic_img_size=True,  # local views are narrower
        drop_path_rate=0.1,
    )


def score_backbone(pad, vocab, causal=False, arch="small"):
    enc = TextEncoder(pad, causal=causal, arch=arch)
    enc.bert.resize_token_embeddings(vocab)  # the BPE vocabulary of the scores, not BERT's 30,522 pieces
    return enc


# --------------------------------------------------------------------------- main


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modality", choices=["score", "audio"], required=True)
    p.add_argument("--objective", choices=["lejepa", "ntp"], default="lejepa")
    p.add_argument("--good-views", type=float, nargs="?", const=1.0, default=0.0, metavar="Q",
                   help="fraction of training items whose views draw different observations (1 with the flag)")  # fmt: skip
    p.add_argument("--window", type=int, default=4, help="measures per excerpt (the world state)")
    p.add_argument("--arch", choices=list(ARCH), default="small")
    p.add_argument("--views", type=int, nargs=2, default=[2, 6])
    p.add_argument("--gscale", type=float, nargs=2, default=[0.5, 1.0])
    p.add_argument("--lscale", type=float, nargs=2, default=[0.15, 0.5])
    p.add_argument("--mask", type=float, default=0.15)
    p.add_argument("--max-len", type=int, default=256, help="score: ids per global view (local views: half)")
    p.add_argument("--width", type=int, default=256, help="audio: frames per global view after resizing")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--epoch-size", type=int, default=25600)
    p.add_argument("--steps", type=int, default=-1)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--lamb", type=float, default=0.02)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--val-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--cache-dir", type=Path, default=ROOT / "runs")
    args = p.parse_args(argv)
    if args.objective == "ntp" and args.modality != "score":
        p.error("--objective ntp is score only")
    return args


def main(argv=None):
    args = parse_args(argv)
    spt.set(cache_dir=str(args.cache_dir.resolve()), requeue_checkpoint_every_n_steps=500)
    spt.make_it_fast()
    torch.backends.cuda.enable_cudnn_sdp(False)
    corpus = Corpus()
    tok = _Tok(corpus.meta)
    key = KEY[args.modality]
    train_tf, val_tf = view_transforms(args, tok)
    rows, is_test = eval_rows(corpus, args.window)
    train = spt.data.FromTorchDataset(Excerpts(corpus, args.modality, args.window, args.good_views), [key, "pair_id", "is_test"], transform=train_tf)
    val = spt.data.FromTorchDataset(Excerpts(corpus, args.modality, args.window, rows=rows, is_test=is_test), [key, "pair_id", "is_test"], transform=val_tf)

    def loader(ds, is_train):
        return torch.utils.data.DataLoader(
            ds, batch_size=args.batch_size, sampler=EpochSampler(len(ds), args.epoch_size) if is_train else None,
            drop_last=is_train, pin_memory=True, num_workers=args.workers, persistent_workers=args.workers > 0,
        )  # fmt: skip

    data = spt.data.DataModule(train=loader(train, True), val=loader(val, False))
    width = ARCH[args.arch][0]
    if args.objective == "ntp":
        nets, fwd = {"backbone": score_backbone(tok.pad_token_id, corpus.meta["vocab"], causal=True, arch=args.arch)}, forward.next_token
    else:
        model = LeJEPA(f"vit_{args.arch}_patch16_224", lamb=args.lamb)
        model.backbone = audio_backbone(args) if args.modality == "audio" else score_backbone(tok.pad_token_id, corpus.meta["vocab"], arch=args.arch)
        nets, fwd = {"model": model}, forward.lejepa
    total = args.epoch_size // args.batch_size * args.epochs if args.steps < 0 else args.steps
    module = spt.Module(
        **nets, key=key, forward=fwd, n_global=args.views[0],
        hparams={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        optim={
            "optimizer": {"type": "AdamW", "lr": args.lr, "weight_decay": 0.05, "betas": (0.9, 0.999), **({"fused": False} if args.clip > 0 else {})},
            "scheduler": {"type": "LinearWarmupCosineAnnealing", "peak_step": min(10 / args.epochs, 0.05), "start_factor": 0.01,
                          "end_lr": args.lr / 1000, "total_steps": total},
            "interval": "step",
        },
    )  # fmt: skip
    trainer = {
        "_target_": "lightning.pytorch.Trainer",
        "devices": 1,
        "log_every_n_steps": 10,
        "max_epochs": args.epochs,
        "max_steps": args.steps,
        "check_val_every_n_epoch": args.val_every,
        "num_sanity_val_steps": -1,
        "precision": "bf16-mixed" if torch.cuda.is_available() else "32",
        **({"gradient_clip_val": args.clip} if args.clip > 0 else {}),
        "callbacks": [
            {"_target_": "stable_pretraining.callbacks.OnlineWriter", "path": "embeddings", "during": "validation",
             "names": ["embedding", "proj", "pair_id", "is_test"], "save_sanity_check": True, "all_gather": False},
            {"_target_": "stable_pretraining.callbacks.RankMe", "name": "rankme", "target": "embedding", "queue_length": 2048, "target_shape": width},
        ],
    }  # fmt: skip
    print("run:", " ".join(sys.argv[1:]), "| train excerpts", len(train), "| eval", len(rows), f"({int(is_test.sum())} test)", flush=True)
    spt.Manager(trainer=trainer, module=module, data=data, seed=args.seed)()


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
