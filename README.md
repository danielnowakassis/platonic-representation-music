<h1 align="center">The Platonic Representation Hypothesis, in Music</h1>

<p align="center">
An audio encoder and a score encoder, trained <b>separately</b> and never shown a single audio–score pair,<br>
end up with representations that one rotation maps onto each other.
</p>

Balestriero & LeCun ([*Proving and Improving the Platonic Representation Hypothesis with JEPAs*](https://arxiv.org/abs/2610.39302), arXiv 2610.39302, 2026) prove that
JEPAs trained on different modalities learn the same embedding up to one rotation. The condition is that their
positive pairs are **two observations of the same world state** (*good views*). Positives that are corruptions of a
single observation (*bad views*), or the prefix and continuation of next-token prediction, align only partly.

The paper tests this with images and text. This repository runs the same test on **music**, with two modalities that
describe one world:

| | world state | observation | good views | bad views |
|---|---|---|---|---|
| **score** | 4 measures of a piece | MusicXML → [MxlTok](MxlTok-main) LMX tokens → BPE | other *editions* of the same measures | masked spans of one edition |
| **audio** | the same 4 measures | log-mel spectrogram | other *performances* (soundfont, instrumentation) | crops and masks of one performance |

Each modality's encoder is trained alone, with the paper's recipe and code. Audio–score pairs are used only
afterwards, to fit one rotation and measure alignment.

## Watch and listen

Click a preview to open the video with sound. Scores are engraved from the original MusicXML; the audio is exactly
what the audio encoder hears, synthesized from the same notes.

<table>
<tr>
<td width="50%" valign="top">
<a href="media/views.mp4"><img src="media/views.gif" width="100%" alt="An excerpt of Jane Bingham Abbott's song Just for Today, measures 5 to 8, with its spectrogram and a moving playhead, played three times: with the score's instruments, with timbres swapped at random, and on piano."></a>
<p><b>One excerpt, three performances</b> (<a href="media/views.mp4">mp4, 26 s</a>).<br>
The good views of the audio JEPA: the same notes on the score's own instruments, on randomly swapped timbres and on
piano. The good-view audio encoder learns to map all three to the same point; the bad-view one, trained on crops of
a single performance, keeps them apart.</p>
</td>
<td width="50%" valign="top">
<a href="media/retrieval.mp4"><img src="media/retrieval.gif" width="100%" alt="Three retrieval queries. For each, an audio excerpt plays with its spectrogram, then the score encoder's top three excerpts among 1,000 appear with their cosines; the first two queries, a song and a string quartet, find their own score first, the third does not."></a>
<p><b>Which score is this audio?</b> (<a href="media/retrieval.mp4">mp4, 38 s</a>).<br>
Three test queries through one rotation, from the good-view audio JEPA to the next-token score encoder (seed 0,
R@1 .306). A song by Abbott and a string quartet by Elfrida Andrée find their own score first among 1,000 excerpts
of unseen works. The third query misses: its three answers are other songs in four flats with similar
accompaniment, close in sound if not in notes.</p>
</td>
</tr>
</table>

To get inline playback on GitHub, drag the `.mp4` files into the README editor on github.com; GitHub then hosts
them and plays them in the page.

## Results

<p align="center"><img src="figs/alignment.svg" width="640" alt="Grouped bars of audio-to-score R@1. With the good-view audio JEPA: .034 against the bad-view score JEPA, .079 against the good-view score JEPA, .320 against next-token prediction. With the bad-view audio JEPA: .022, .041 and .165. Random weights: .017. Chance: .001."></p>

**1. Separately trained audio and score encoders align.** Given an audio excerpt, the best pair of encoders retrieves
its exact score among 1,000 held-out excerpts **32% of the time** through a single rotation, and **61%** within the
top 5. Chance is 0.1%, and randomly initialized encoders reach 1.7%. The result holds inside each corpus, where
"song or quartet?" gives nothing away: R@1 .320 on Lieder alone and .299 on string quartets alone. Every test excerpt
comes from a work (song cycle, quartet) never seen in training.

**2. Good views make the audio side platonic, as the theorem predicts.** Training the audio JEPA on *other
performances of the same notes* instead of crops of one performance **roughly doubles alignment** with every score
encoder: .034 → .079 → .320 against .022 → .041 → .165. Good views win in all 27 pairs of seeds; the one
exception inside a corpus is the bad-view score JEPA on quartets (.027 vs .028). Theorem 3 explains why:
every embedding direction an encoder spends on its own modality's nuisance (here, timbre) is lost for alignment.

<p align="center"><img src="figs/nuisance.svg" width="640" alt="Horizontal bars of the scene-explained fraction rho: audio bad views .35, audio good views .90, score bad views .87, score good views .94, score next-token .83."></p>

The bad-view audio JEPA spends most of its embedding on timbre. The excerpt explains only ρ = .35 of it, and a
piano rendering of an excerpt retrieves its own original rendering 4% of the time. With good views ρ rises to .90
and that retrieval to 90%: the encoder now represents the *music*, not the instrument.

**3. Alignment grows steadily through training, and the ordering holds from the first validation to the last.**

<p align="center"><img src="figs/curves.svg" width="640" alt="Lines of R@1 over 200 epochs for the good-view audio JEPA against each score encoder. Next-token prediction rises fastest and plateaus near .32; good views reach .079; bad views reach .034. All start at the random-weights level."></p>

**4. On the score side, next-token prediction wins, which the theory did not predict.** Good views still beat bad
views among score JEPAs (.079 vs .034), but next-token prediction aligns four times better than either. The paper
predicts the opposite ordering, so this is the open question of the project. Our leading explanation:

- **A score has almost no nuisance to discard.** Two editions of the same measures are near-deterministic rewrites,
  so "good" score views add little. The excerpt already explains ρ = .87 of the bad-view score embedding.
- **Trimming crosses world states.** The JEPA's views keep 50–100% (global) or 15–50% (local) of a 4-measure
  excerpt, so two views often show *different measures*. That is a bad view in the paper's sense (Fig. 3c), and it
  teaches the encoder to ignore exactly what tells neighbouring excerpts apart. Next-token prediction always reads the
  whole excerpt.

The ablation that tests this (score JEPAs with no trimming, good and bad views, 3 seeds) is running; see
[In progress](#in-progress).

### Full numbers

Audio → score, 1,000 test excerpts; mean ± std over the 9 pairs of seeds (3 audio × 3 score). Mutual 10-NN fits
nothing (chance ≈ .01). R@1/R@5 retrieve through one rotation fitted on 2,000 validation excerpts (chance .001/.005).

| audio encoder | score encoder | mutual 10-NN | R@1 | R@5 |
|---|---|---|---|---|
| bad views | bad views | .138 ± .004 | .022 ± .003 | .074 ± .006 |
| bad views | good views | .148 ± .004 | .041 ± .004 | .138 ± .007 |
| bad views | next-token | .170 ± .004 | .165 ± .010 | .395 ± .009 |
| good views | bad views | .153 ± .001 | .034 ± .003 | .115 ± .009 |
| good views | good views | .162 ± .002 | .079 ± .006 | .228 ± .016 |
| **good views** | **next-token** | **.202 ± .002** | **.320 ± .012** | **.607 ± .012** |
| random weights | random weights | .072 | .017 | .058 |

Within one corpus (same protocol, test excerpts of that corpus only):

| audio encoder | score encoder | Lieder R@1 (587 test) | Quartets R@1 (387 test) |
|---|---|---|---|
| bad views | bad views | .022 | .028 |
| bad views | good views | .038 | .050 |
| bad views | next-token | .143 | .233 |
| good views | bad views | .039 | .027 |
| good views | good views | .083 | .069 |
| good views | next-token | **.320** | **.299** |
| random weights | random weights | .021 | .031 |

Each encoder's invariance to its own modality's nuisance (3 seeds; ρ over the top 32 whitened directions;
retrieval of the evaluation observation from another observation of the same excerpt, among 3,000):

| encoder | ρ@32 | retrieves the original from... |
|---|---|---|
| audio, bad views | .35 | swapped timbres .03 · piano .04 |
| audio, good views | **.90** | swapped timbres **.84** · piano **.90** |
| score, bad views | .87 | as engraved .32 · no engraving .73 · part by part .86 |
| score, good views | **.94** | as engraved .68 · no engraving .95 · part by part .97 |
| score, next-token | .83 | as engraved .98 · no engraving .98 · part by part .99 |

## Setup

**Data.** The [OpenScore](https://fourscoreandmore.org/openscore/) corpora (CC0): the
[Lieder corpus](https://github.com/OpenScore/Lieder), the
[string quartets](https://github.com/OpenScore/StringQuartets) and the orchestral
[Hauptstimme](https://github.com/MarkGotham/Hauptstimme) movements. Of 1,754 MusicXML files, 1,990 pieces
(movements or songs, up to their first 4 minutes) are usable: **80 hours of music, 162,589 measures**. LMX allows at
most 16 parts, so most orchestral scores are left out. Train, validation and test pieces never share a work (a song
cycle, a quartet), split 70/15/15 by a hash of the work.

**Score modality.** Each file is parsed once by MxlTok; tokens are LMX in `measure_first` order, written measure by
measure so that an excerpt is a contiguous run. BPE with 4,096 ids is learned on the training measures. The four
editions are:

- `ctx`: key, metre and clefs restated at the excerpt's start (the evaluation view);
- `body`: the measures as engraved;
- `plain`: stems, beams, voice and staff numbers removed;
- `pf`: `ctx` read part by part instead of measure by measure.

**Audio modality.** The same parse gives every note's onset, duration, pitch (with transposing instruments
resolved), dynamic and part, timed by the score's tempo marks. Each piece is synthesized offline with
[TinySoundFont](https://github.com/schellingb/TinySoundFont) at 16 kHz, loudness-normalized, and stored as a
64-band log-mel spectrogram at 40 frames/s. The three performances are:

- `orig`: the score's instruments on MuseScore General (the evaluation view);
- `swap`: every part on a timbre drawn per piece from harpsichord, vibraphone, organ, guitar, harp, choir… (TimGM6mb);
- `piano`: everything on piano (FluidR3 Mono).

A check on 40 pieces found rendered onsets within 0–1 frame (25 ms) of the written ones in every rendering, and no
silent frame while a note sounds.

**Training.** This is the recipe of [`prh-proof-main`](prh-proof-main), unchanged:

- stable-pretraining's `LeJEPA` (invariance to the global views' mean + SIGReg, λ = .02);
- 2 global + 6 local views, trimmed (50–100% / 15–50%) and 15% masked;
- AdamW (lr 5·10⁻⁴, weight decay .05), warmup + cosine schedule, gradient clipping 1;
- batch 256, 20k steps.

The score encoder is the paper's BERT-S (384 wide, 12 layers, `[CLS]`-pooled). The audio encoder is a ViT-S/16 on
one-channel 64 × 256 log-mel images, the excerpt resized in time like `RandomResizedCrop`. Next-token prediction is
the paper's control: the same BERT-S made causal, with a tied softmax head and mean pooling. A score run takes about
3.3 GPU-hours on an A100 slice, an audio run about 1.

**Evaluation.** This follows the paper's protocol (`prh.metrics.alignment`). There are 2,000 validation and 1,000
test excerpts from held-out works, non-overlapping and spread over pieces; each excerpt is 4 measures (median 8 s).
Centring and the rotation are fitted on the validation pairs; R@1/R@5 and mutual 10-NN are reported on the test pairs.

## Caveats

- **The audio is synthesized from the same notes.** The performances differ in timbre and instrumentation, not in
  timing, tempo, expression or recording conditions. Real recordings are the natural next test. Hauptstimme ships
  audio alignments for IMSLP recordings, and piano datasets such as MAESTRO/ASAP pair performances with scores.
- **Pooling differs between arms.** Next-token prediction mean-pools its tokens while the JEPAs use `[CLS]`, as in
  the paper's code. Part of next-token prediction's lead may come from that.
- **Retrieval is strict.** Test excerpts of one piece can repeat material, and R@1 counts a near-identical excerpt
  as a miss.
- **Random encoders are well above chance** (mutual 10-NN .072, R@1 .017). Coarse properties such as instrumentation
  and note density survive random networks, so that is the floor to compare with, not chance.
- **The scale is small.** Each arm has 3 seeds and one model size, and the training set is 57 hours of music.

## In progress

| run | question | status |
|---|---|---|
| score JEPA, good and bad views, **no trimming** (3 seeds each) | Does trimming across measures explain why next-token prediction leads? Theory: good views should rise toward it. | running |

## Reproduce

The data steps need CPUs only; each training run needs one GPU (an A100 slice took 1–3.3 h per run).

```bash
# environment: Python 3.11+, PyTorch with CUDA
pip install "stable-pretraining @ git+https://github.com/galilai-group/stable-pretraining@ab836bf699a2be712dfcf980a5eb70d36391e876" \
    transformers timm pandas scipy tinysoundfont soundfile
pip install --no-deps -e MxlTok-main

# data: the three OpenScore repositories (only .mxl files are needed) into data/raw/{Lieder,StringQuartets,Hauptstimme},
# soundfonts into data/soundfonts/{MuseScore_General.sf3,FluidR3Mono_GM.sf3,TimGM6mb.sf2}
python prep.py scores        # parse 1,754 MusicXML files -> 1,990 pieces, tokens and note events, work-level split
python prep.py bpe           # BPE (4,096 ids) on the training measures
python prep.py views         # the four score editions, per (measure, part)
python prep.py render        # three performances of every piece -> log-mel

# training: 5 arms x 3 seeds
for s in 0 1 2; do
  python music_train.py --modality audio --good-views --seed $s
  python music_train.py --modality audio --seed $s
  python music_train.py --modality score --good-views --seed $s
  python music_train.py --modality score --seed $s
  python music_train.py --modality score --objective ntp --seed $s
done

python music_eval.py align && python music_eval.py rho    # -> results/
python3 make_figures.py      # figs/*.svg from results/*.csv
pip install verovio resvg-py matplotlib    # and ffmpeg
python make_videos.py views && python make_videos.py retrieval && python make_videos.py gifs   # media/
```

## Code

| file | what it does |
|---|---|
| `music_prh/scores.py` | one MusicXML parse → LMX tokens per measure (as engraved and with signatures restated) and timed note events |
| `prep.py` | corpus, split, BPE, score editions, synthesis and log-mel |
| `music_train.py` | one training arm: datasets, the audio view, backbones; the rest is `prh-proof-main` and stable-pretraining |
| `music_eval.py` | alignment of every audio × score run per epoch and per corpus; scene-explained fraction ρ |
| `make_figures.py` | the figures above, as SVG, from `results/` |
| `make_videos.py` | the videos: Verovio engravings, synthesized audio, retrieval through the fitted rotation; GIF previews |
| `results/` | `alignment_epochs.csv`, `alignment_final.csv`, `rho.csv` |
| `MxlTok-main/`, `prh-proof-main/` | the MusicXML tokenizer (Poltronieri et al., ISMIR 2026) and the paper's code (Balestriero & LeCun), MIT |

## License

The code of this repository is released under the [MIT License](LICENSE). `MxlTok-main/` and `prh-proof-main/` keep
their own (MIT) licenses; scores, soundfonts and the paper keep theirs (see Credits).

## Credits

Scores: OpenScore Lieder, String Quartets and Hauptstimme corpora (Mark Gotham and contributors, CC0).
Soundfonts: MuseScore General and FluidR3 Mono (MIT), TimGM6mb (GPL-2.0).
Tokenizer: [MxlTok](https://github.com/andreamust/MxlTok). Engraving: [Verovio](https://www.verovio.org) (LGPL-3.0). Theory, training recipe and evaluation:
[prh-proof](https://github.com/galilai-group/prh-proof).

```bibtex
@article{balestriero2026prh,
  title  = {Proving and Improving the Platonic Representation Hypothesis with {JEPAs}},
  author = {Balestriero, Randall and LeCun, Yann},
  year   = {2026}
}
@inproceedings{poltronieri2026notation,
  title     = {Does Notation Matter? {MusicXML} Tokenisation for Symbolic Music Generation and Understanding},
  author    = {Poltronieri, Andrea and Spanio, Matteo and Chieppa, Simone and Serra, Xavier and Rocamora, Mart{\'i}n},
  booktitle = {Proceedings of the 27th International Society for Music Information Retrieval Conference (ISMIR)},
  year      = {2026}
}
```
