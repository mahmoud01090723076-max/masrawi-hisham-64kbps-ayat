"""Per-ayah cutting pipeline for a page-based Quran recitation master.

Pipeline: page mp3 -> ASR word timings -> DP alignment to the mushaf text ->
ayah unit boundaries at pause centres -> wav slice -> loudnorm -19 LUFS ->
64 kbps mp3 -> verify by re-transcribing the cut file.
"""
import json, os, re, subprocess, sys, wave, difflib, bisect
import numpy as np

sys.path.insert(0, "/downloads/pipe")
from qdata import Quran, norm_ar, is_basmalah

SR = 22050
MODEL_DIR = "/tmp/models"
_ASR = None


# ---------------------------------------------------------------- ASR
def asr_model():
    global _ASR
    if _ASR is None:
        from faster_whisper import WhisperModel
        _ASR = WhisperModel("small", device="cpu", compute_type="int8",
                            cpu_threads=1, download_root=MODEL_DIR)
    return _ASR


def asr_words(path, cache=None):
    if cache and os.path.exists(cache):
        return json.load(open(cache))
    m = asr_model()
    segs, info = m.transcribe(path, language="ar", word_timestamps=True,
                              beam_size=5, vad_filter=False,
                              condition_on_previous_text=False)
    out = []
    for s in segs:
        for w in (s.words or []):
            t = w.word.strip()
            n = norm_ar(t)
            if not n:
                continue
            out.append({"start": round(w.start, 3), "end": round(w.end, 3),
                        "text": t, "norm": n})
    res = {"path": path, "duration": info.duration, "words": out}
    if cache:
        json.dump(res, open(cache, "w"), ensure_ascii=False)
    return res


# ---------------------------------------------------------------- audio
def decode(path, sr=SR):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "2",
                          "-ar", str(sr), "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.int16).reshape(-1, 2).copy()


def envelope(x, sr=SR, hop_ms=10):
    hop = sr * hop_ms // 1000
    mono = x.mean(axis=1)
    n = len(mono) // hop
    rms = np.sqrt((mono[:n * hop].reshape(n, hop) ** 2).mean(axis=1)) / 32768.0
    return 20 * np.log10(np.maximum(rms, 1e-9)), hop_ms / 1000.0


def gap_cut(env, hop, t_a, t_b, thr_floor=-26.0):
    """Return the cut time inside the gap [t_a, t_b]: centre of the longest
    quiet run, else 25 ms before t_b (start of the next word)."""
    i0 = max(0, int(t_a / hop))
    i1 = min(len(env), int(np.ceil(t_b / hop)))
    if i1 - i0 < 2:
        return max(t_a, t_b - 0.025)
    seg = env[i0:i1]
    thr = max(thr_floor, float(np.percentile(env, 60)) - 9.0)
    quiet = seg < thr
    runs, i = [], 0
    while i < len(quiet):
        if quiet[i]:
            j = i
            while j < len(quiet) and quiet[j]:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    if not runs:
        return max(t_a, t_b - 0.025)
    a, b = max(runs, key=lambda r: r[1] - r[0])
    return (i0 + (a + b) / 2.0) * hop


# ---------------------------------------------------------------- alignment
def sim(a, b):
    if a == b:
        return 1.0
    la = len(a); lb = len(b)
    if not la or not lb:
        return 0.0
    lo = la if la < lb else lb
    hi = lb if la < lb else la
    if 3 * lo < hi:          # ratio can never reach 0.5
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def align(exp, got, gap=-0.9, thresh=0.55):
    """Global alignment. Returns list of (exp_idx, asr_idx) for matched pairs."""
    n, m = len(exp), len(got)
    NEG = -1e9
    dp = np.full((n + 1, m + 1), NEG, dtype=np.float32)
    ptr = np.zeros((n + 1, m + 1), dtype=np.int8)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        dp[i, 0] = dp[i - 1, 0] + gap
        ptr[i, 0] = 1
    for j in range(1, m + 1):
        dp[0, j] = dp[0, j - 1] + gap
        ptr[0, j] = 2
    for i in range(1, n + 1):
        a = exp[i - 1]
        for j in range(1, m + 1):
            r = sim(a, got[j - 1])
            s = 1.2 * r if r >= thresh else -0.6
            best = dp[i - 1, j - 1] + s
            p = 0
            if dp[i - 1, j] + gap > best:
                best = dp[i - 1, j] + gap
                p = 1
            if dp[i, j - 1] + gap > best:
                best = dp[i, j - 1] + gap
                p = 2
            dp[i, j] = best
            ptr[i, j] = p
    pairs = []
    i, j = n, m
    while i > 0 or j > 0:
        p = ptr[i, j]
        if i > 0 and j > 0 and p == 0:
            if sim(exp[i - 1], got[j - 1]) >= thresh:
                pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif i > 0 and (p == 1 or j == 0):
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


# ---------------------------------------------------------------- units
def build_units(q, ayah_indices, asr, pairs, exp_words=None, exp_owner=None):
    """Group ASR words into recitation units: one per ayah, plus a basmalah
    unit (key NNN000) wherever the reciter reads the basmalah at a surah start.

    A surah boundary is detected structurally: consecutive matched ayahs that
    belong to different surahs, with unmatched ASR words between them. Those
    words are the basmalah (the mushaf text has no basmalah token)."""
    got = [w["norm"] for w in asr["words"]]
    n_asr = len(got)
    if exp_words is None or exp_owner is None:
        exp_words, exp_owner = [], []
        for ai in ayah_indices:
            for w in q.ayah_words(ai):
                n = norm_ar(w)
                if n:
                    exp_words.append(n); exp_owner.append(ai)
    mm = {}
    matched_asr = set()
    for e, a in pairs:
        mm.setdefault(exp_owner[e], []).append(a)
        matched_asr.add(a)
    units = []
    prev_unit = None
    prev_ayah = None
    for ai in ayah_indices:
        if ai not in mm:
            continue
        i0 = min(mm[ai]); i1 = max(mm[ai])
        surah = int(q.ayah_key(ai)[:3])
        if prev_ayah is not None:
            ps = int(q.ayah_key(prev_ayah)[:3])
            if surah != ps:
                lo = max(mm[prev_ayah]); hi = i0
                betw = [k for k in range(lo + 1, hi) if k not in matched_asr]
                if 2 <= len(betw) <= 9:
                    units.append({"kind": "basmalah", "ayah": ai, "key": "%03d000" % surah,
                                  "i0": min(betw), "i1": max(betw)})
            elif prev_unit is not None and i0 - 1 >= prev_unit["i1"]:
                prev_unit["i1"] = i0 - 1        # unmatched words stay with the earlier ayah
        u = {"kind": "ayah", "ayah": ai, "key": q.ayah_key(ai), "i0": i0, "i1": i1}
        units.append(u)
        prev_unit = u; prev_ayah = ai
    units.sort(key=lambda u: u["i0"])
    if units:
        units[0]["i0"] = 0          # first unit owns the audio before its first word
    # a unit whose ASR span is far shorter than its text (garbled or merged ASR,
    # e.g. "طاها" heard as one word) takes the whole gap between its neighbours
    from collections import Counter
    need_by_ayah = Counter(exp_owner)
    for k, u in enumerate(units):
        if u["kind"] != "ayah":
            continue
        need = need_by_ayah.get(u["ayah"], 0)
        span = u["i1"] - u["i0"] + 1
        if need and span <= 0.5 * need:
            lo = units[k-1]["i1"] + 1 if k > 0 else 0
            hi = units[k+1]["i0"] - 1 if k + 1 < len(units) else n_asr - 1
            if hi >= lo:
                u["i0"] = lo; u["i1"] = hi
    return units


def unit_bounds(units, asr, env, hop, page_dur):
    """Cut times: start of the first unit and boundary after each unit."""
    words = asr["words"]
    starts = [words[u["i0"]]["start"] for u in units]
    ends = [words[u["i1"]]["end"] for u in units]
    cuts = [0.0]
    for k in range(1, len(units)):
        cuts.append(gap_cut(env, hop, ends[k - 1], starts[k]))
    cuts.append(min(page_dur, ends[-1] + 0.35))
    return cuts



def gap_cut2(env, hop, t_end_last, t_start_next, min_run_ms=60, rel_db=4.0, floor_db=-22.0, max_ahead=None):
    """Cut inside the pause between two words.

    Windows tried in order: [end-0.25, next+0.60], [end-0.45, next+1.60],
    [end-0.60, next+3.00]. In each, quiet = frames <= (window min + rel_db) and
    run length >= min_run_ms; the cut is the centre of the longest quiet run.
    The first candidate whose energy <= floor_db wins; otherwise the deepest
    frame of the FIRST window is used (never a different word's pause)."""
    first = None
    for a_off, b_off in ((-0.25, 0.60), (-0.45, 1.60), (-0.60, 3.00)):
        a = max(0.0, t_end_last + a_off)
        b = t_start_next + b_off
        if max_ahead is not None:
            b = min(b, t_start_next + max_ahead)   # never cut past the middle of the next word
        b = max(a + 0.05, b)
        i0 = max(0, int(a / hop)); i1 = min(len(env), int(np.ceil(b / hop)))
        if i1 - i0 < 3:
            continue
        seg = env[i0:i1]
        thr = float(seg.min()) + rel_db
        quiet = seg <= thr
        runs = []; i = 0
        while i < len(quiet):
            if quiet[i]:
                j = i
                while j < len(quiet) and quiet[j]:
                    j += 1
                runs.append((i, j)); i = j
            else:
                i += 1
        need = max(1, int(round(min_run_ms / 1000.0 / hop)))
        runs = [r for r in runs if r[1] - r[0] >= need]
        if first is None:
            first = (i0, seg)
        if not runs:
            continue
        r = max(runs, key=lambda r: r[1] - r[0])
        cut = (i0 + (r[0] + r[1]) / 2.0) * hop
        if env_at(env, hop, cut) <= floor_db:
            return cut
    if first is not None:
        i0, seg = first
        return (i0 + int(np.argmin(seg))) * hop
    return max(0.0, t_start_next - 0.025)


def env_at(env, hop, t):
    i = int(round(t / hop))
    if i < 0 or i >= len(env):
        return -120.0
    return float(env[i])


def align_banded(exp, got, band=400, gap=-0.9, thresh=0.55):
    """Same objective as align() but only fills a diagonal band (|i-j| <= band).
    Falls back to full align() if the optimal path touches the band edge."""
    n, m = len(exp), len(got)
    if abs(n - m) > band:
        band = abs(n - m) + 50
    NEG = -1e9
    W = 2 * band + 1
    dp = np.full((n + 1, W), NEG, dtype=np.float32)
    ptr = np.zeros((n + 1, W), dtype=np.int8)

    def col(i, j):  # j -> index in row i
        return j - i + band

    dp[0, col(0, 0)] = 0.0
    for j in range(1, min(m, band) + 1):
        c = col(0, j)
        if 0 <= c < W:
            dp[0, c] = dp[0, c - 1] + gap if c > 0 else NEG
            ptr[0, c] = 2
    for i in range(1, n + 1):
        c0 = col(i, i)
        if 0 <= c0 < W:
            prev = dp[i - 1, col(i - 1, i - 1)] if 0 <= col(i - 1, i - 1) < W else NEG
            dp[i, c0] = prev + gap
            ptr[i, c0] = 1
        a = exp[i - 1]
        lo = max(1, i - band); hi = min(m, i + band)
        for j in range(lo, hi + 1):
            c = col(i, j)
            r = sim(a, got[j - 1])
            s = 1.2 * r if r >= thresh else -0.6
            best = NEG; p = 0
            cd = col(i - 1, j - 1)
            if 0 <= cd < W and dp[i - 1, cd] > NEG / 2:
                best = dp[i - 1, cd] + s
            cu = col(i - 1, j)
            if 0 <= cu < W and dp[i - 1, cu] > NEG / 2 and dp[i - 1, cu] + gap > best:
                best = dp[i - 1, cu] + gap; p = 1
            cl = col(i, j - 1)
            if 0 <= cl < W and dp[i, cl] > NEG / 2 and dp[i, cl] + gap > best:
                best = dp[i, cl] + gap; p = 2
            dp[i, c] = best
            ptr[i, c] = p
    # traceback; detect band-edge contact
    pairs = []
    i, j = n, m
    edge = False
    while i > 0 or j > 0:
        c = col(i, j)
        if not (0 <= c < W):
            edge = True
            break
        p = ptr[i, c]
        if i > 0 and j > 0 and p == 0:
            if sim(exp[i - 1], got[j - 1]) >= thresh:
                pairs.append((i - 1, j - 1))
            i -= 1; j -= 1
        elif i > 0 and (p == 1 or j == 0):
            i -= 1
        else:
            j -= 1
    if edge:
        return align(exp, got, gap=gap, thresh=thresh)
    pairs.reverse()
    return pairs


_GAP_MODEL = None


def _gap_model():
    global _GAP_MODEL
    if _GAP_MODEL is None:
        from faster_whisper import WhisperModel
        _GAP_MODEL = WhisperModel("small", device="cpu", compute_type="int8",
                                  cpu_threads=1, download_root="/tmp/models")
    return _GAP_MODEL


def find_gaps(a, min_gap=6.0):
    prev = 0.0
    gaps = []
    for w in a["words"]:
        if w["start"] - prev >= min_gap:
            gaps.append((round(prev, 2), round(w["start"], 2)))
        prev = max(prev, w["end"])
    if a["duration"] - prev >= min_gap:
        gaps.append((round(prev, 2), round(a["duration"], 2)))
    return gaps


def patch_gaps(a, mp3, min_gap=6.0):
    """Re-transcribe stretches the first ASR pass left empty (it drops audio)."""
    gaps = find_gaps(a, min_gap)
    if not gaps:
        return a, []
    m = _gap_model()
    new = []
    for (t0, t1) in gaps:
        tmp = "/tmp/gap_%s.wav" % abs(hash((mp3, t0, t1)))
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(t0), "-to", str(t1),
                        "-i", mp3, "-ar", "16000", "-ac", "1", tmp], check=True)
        segs, _info = m.transcribe(tmp, language="ar", word_timestamps=True, beam_size=5,
                                   vad_filter=False, condition_on_previous_text=False)
        got = []
        for sg in segs:
            for w in (sg.words or []):
                n = norm_ar(w.word.strip())
                if n:
                    got.append({"start": round(w.start + t0, 3), "end": round(w.end + t0, 3),
                                "text": w.word.strip(), "norm": n})
        if len(got) >= 2:
            new += got
        os.remove(tmp)
    if new:
        a = dict(a)
        a["words"] = sorted(a["words"] + new, key=lambda w: w["start"])
        a["patched_gaps"] = len(gaps)
    return a, gaps
