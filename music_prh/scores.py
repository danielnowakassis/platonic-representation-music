"""One MusicXML file read once, into the two renderings of its music: LMX tokens per measure, and note events.

Both come from the same parse (``mxltok.read_musicxml``), so measure ``i`` of the tokens and measure ``i`` of the
performance are the same music by construction: the score side never sees a sound, the audio side never sees a token,
and the measure index is the only link between them (used offline, to cut the evaluation pairs).

Tokens are MxlTok's ``measure_first`` LMX, written measure by measure so that an excerpt is a contiguous run of measures:

    measure part:start part:instrument:Voice <notes ...> part:end part:start part:instrument:Piano <notes ...> part:end

Unlike ``MXLTokenizer.encode``, a measure a part leaves empty still gets its ``part:start ... part:end`` slot, so parts
never drift apart. A score states its key, metre and clefs once; an excerpt from the middle would lose them, so every
measure also comes in a second form (``ctx``) that restates them, as an engraver does at the start of each system.
"""

import re
import zipfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
from mxltok import MXLTokenizer, TokenizerConfig, read_musicxml
from mxltok.encoding import PartEncoder, _State  # the per-measure loop of PartEncoder.encode, see measure_tokens
from mxltok.instruments import instrument_category
from mxltok.score import Attributes, Backup, Barline, Direction, Forward, Note, measure_onsets

TOKENIZER = MXLTokenizer(TokenizerConfig(arrangement="measure_first", add_bos_eos=False, prepend_instruments=False))
MAX_PARTS = 16  # LMX has no ``num_parts`` beyond 16; larger scores (most of the orchestral ones) are skipped

_STEP = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_VELOCITY = {"ppp": 28, "pp": 40, "p": 52, "mp": 64, "mf": 76, "f": 90, "ff": 104, "fff": 116, "sfz": 104, "sf": 104,
             "fp": 90, "rfz": 100}
#: General MIDI program (0-based) for a part without one, by MxlTok instrument category
_PROGRAM = {"Piano": 0, "Chromatic-Percussion": 11, "Organ": 19, "Guitar": 24, "Bass": 32, "Strings": 48, "Ensemble": 48,
            "Brass": 61, "Reed": 68, "Pipe": 73, "Voice": 52, "Other": 0}
_SIGNATURE = ("key:", "time:", "clef:")
_ID = {t: i for i, t in enumerate(TOKENIZER.vocab)}
_UNK = TOKENIZER.unk_id


@dataclass
class Piece:
    """A parsed score.

    Attributes:
        body: ``[measures]`` lists of token ids, the measure as written.
        ctx: ``[measures]`` lists of token ids, the measure with the running key, metre and clefs restated.
        start: ``[measures + 1]`` measure onsets in seconds at the score's own tempo (the last is the end).
        notes: ``[n, 5]`` float32 rows ``(onset s, duration s, MIDI pitch, velocity, part)``, sorted by onset.
        programs: General MIDI program of each part.
        ends: measures that close with a final barline (a multi-movement file has one per movement).
    """

    body: list[list[int]]
    ctx: list[list[int]]
    start: np.ndarray
    notes: np.ndarray
    programs: list[int]
    ends: list[int]


def _transpositions(path):
    """Chromatic ``<transpose>`` of each part id (written pitch to sounding pitch), which MxlTok does not read."""
    path = Path(path)
    if path.suffix == ".mxl":
        with zipfile.ZipFile(path) as z:
            name = next(n for n in z.namelist() if not n.startswith("META-INF") and n.endswith((".xml", ".musicxml")))
            xml = z.read(name).decode("utf-8", "replace")
    else:
        xml = path.read_text(errors="replace")
    out = {}
    for part in re.finditer(r'<part id="([^"]+)">(.*?)</part>', xml, re.S):
        t = re.search(r"<transpose\b.*?</transpose>", part.group(2), re.S)
        if t:
            chrom = re.search(r"<chromatic>\s*(-?[\d.]+)", t.group(0))
            octave = re.search(r"<octave-change>\s*(-?\d+)", t.group(0))
            out[part.group(1)] = round(float(chrom.group(1)) if chrom else 0) + 12 * (int(octave.group(1)) if octave else 0)
    return out


def measure_tokens(part):
    """Tokens of each measure of ``part`` as written, and the same with the running signatures restated.

    Mirrors the loop of ``PartEncoder.encode`` (whose state carries clefs across measures), keeping one token list
    per measure, empty when the measure holds nothing to encode.
    """
    enc, state, running = PartEncoder(TOKENIZER.config), _State(), {}
    body, ctx = [], []
    for measure in part.measures:
        state.start_measure()
        tokens = [t for event in enc._measure_events(measure, state) for t in event]
        repeats = [e.repeat for e in measure.elements if isinstance(e, Barline)]
        tokens = ["repeat:backward"] * repeats.count("backward") + ["repeat:forward"] * repeats.count("forward") + tokens
        # signatures this measure states itself, as (kind, staff) -> tokens; "clef:G2 staff:1" is two tokens
        own, i = {}, 0
        while i < len(tokens):
            t = tokens[i]
            if t.startswith(_SIGNATURE):
                group = [t]
                if t.startswith("time:num") and i + 1 < len(tokens) and tokens[i + 1].startswith("time:den"):
                    group.append(tokens[i + 1])
                if t.startswith("clef:") and i + 1 < len(tokens) and tokens[i + 1].startswith("staff:"):
                    group.append(tokens[i + 1])
                own[(t.split(":")[0], group[-1] if t.startswith("clef:") and len(group) > 1 else "")] = group
                i += len(group)
            else:
                i += 1
        restated = [t for key, group in running.items() if key not in own for t in group]
        body.append(tokens)
        ctx.append(restated + tokens)
        running.update(own)
    return body, ctx


def _performance(score, transpose):
    """Measure onsets in quarters, tempo marks, and notes ``(onset q, duration q, pitch, velocity, part)``."""
    n = max(len(p.measures) for p in score.parts)
    length = [Fraction(0)] * n  # a measure lasts as long as its longest part says
    for part in score.parts:
        for i, measure in enumerate(part.measures):
            cursor = reach = Fraction(0)
            for e in measure.elements:
                if isinstance(e, Note) and not e.chord:
                    cursor += e.duration
                elif isinstance(e, Forward):
                    cursor += e.duration
                elif isinstance(e, Backup):
                    cursor -= e.duration
                reach = max(reach, cursor)
            length[i] = max(length[i], reach)
    start = [Fraction(0)]
    for q in length:
        start.append(start[-1] + q)

    notes, tempi = [], []
    for k, part in enumerate(score.parts):
        shift, velocity, open_ties = transpose.get(part.id, 0), _VELOCITY["mf"], {}
        for i, measure in enumerate(part.measures):
            for e, onset in zip(measure.elements, measure_onsets(measure)):
                t = start[i] + onset
                if isinstance(e, Direction):
                    if e.kind == "tempo":
                        tempi.append((t, min(240.0, max(30.0, float(e.value)))))
                    elif e.kind == "dynamics":
                        velocity = _VELOCITY.get(e.value, velocity)
                elif isinstance(e, Note) and e.is_pitched and not e.grace and e.duration > 0:
                    pitch = 12 * (e.octave + 1) + _STEP[e.step] + round(e.alter) + shift
                    if not 0 <= pitch <= 127:
                        continue
                    tied = open_ties.pop(pitch, None)
                    if "stop" in e.ties and tied is not None and tied[0] + tied[1] == t:
                        row = tied  # a tied note sounds once: extend the note it continues
                        row[1] += e.duration
                    else:
                        row = [t, e.duration, pitch, velocity, k]
                        notes.append(row)
                    if "start" in e.ties:
                        open_ties[pitch] = row
    return start, tempi, notes


def _seconds(tempi):
    """Map from quarters to seconds under piecewise-constant tempo (96 quarters per minute before the first mark)."""
    marks = sorted({float(t): bpm for t, bpm in sorted(tempi)}.items())  # the last mark at a position wins
    if not marks or marks[0][0] > 0:
        marks.insert(0, (0.0, marks[0][1] if marks else 96.0))
    q = np.array([m[0] for m in marks])
    spq = 60.0 / np.array([m[1] for m in marks])
    t = np.concatenate([[0.0], np.cumsum(np.diff(q) * spq[:-1])])

    def to_seconds(x):
        x = np.asarray(x, dtype=np.float64)
        j = np.clip(np.searchsorted(q, x, side="right") - 1, 0, len(q) - 1)
        return t[j] + (x - q[j]) * spq[j]

    return to_seconds


def load(path) -> Piece:
    """Parse one MusicXML file. Raises ``MxlTokError`` or ``ValueError`` for scores LMX cannot write."""
    score = read_musicxml(path)
    if not 1 <= len(score.parts) <= MAX_PARTS:
        raise ValueError(f"{len(score.parts)} parts")
    n = max(len(p.measures) for p in score.parts)
    per_part = [measure_tokens(p) for p in score.parts]
    names = [f"part:instrument:{instrument_category(p)}" for p in score.parts]
    body, ctx = [], []
    for i in range(n):
        for out, which in ((body, 0), (ctx, 1)):
            tokens = ["measure"]
            for name, both in zip(names, per_part):
                tokens += ["part:start", name, *(both[which][i] if i < len(both[which]) else []), "part:end"]
            out.append([_ID.get(t, _UNK) for t in tokens])  # e.g. a rare tuplet ratio: <UNK>, not a lost score

    start, tempi, notes = _performance(score, _transpositions(path))
    sec = _seconds(tempi)
    if not notes:
        raise ValueError("no pitched notes")
    rows = np.array([[float(a), float(a + d), p, v, k] for a, d, p, v, k in notes], dtype=np.float64)
    on, off = sec(rows[:, 0]), sec(rows[:, 1])
    rows = np.stack([on, off - on, rows[:, 2], rows[:, 3], rows[:, 4]], 1).astype(np.float32)
    programs = [
        (p.midi_program - 1) % 128 if p.midi_program else _PROGRAM.get(instrument_category(p), 0) for p in score.parts
    ]
    ends = sorted(
        {
            i
            for p in score.parts
            for i, m in enumerate(p.measures)
            if any(isinstance(e, Barline) and e.style == "light-heavy" and e.repeat is None for e in m.elements)
        }
    )
    order = np.argsort(rows[:, 0], kind="stable")
    return Piece(body, ctx, sec([float(s) for s in start]).astype(np.float64), rows[order], programs, ends)
