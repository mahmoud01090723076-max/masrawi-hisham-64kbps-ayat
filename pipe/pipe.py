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
def build_units(q, ayah_indices, asr, pairs):
    """Group ASR words into recitation units (basmalah + one unit per ayah).

    Returns list of dicts: {kind: 'ayah'|'basmalah', key, ayah, i0, i1}
    where i0/i1 are inclusive ASR word indices.
    """
    got = [w["norm"] for w in asr["words"]]
    n_asr = len(got)
    exp_words, exp_owner = [], []
    for ai in ayah_indices:
        for w in q.ayah_words(ai):
            exp_words.append(norm_ar(w))
            exp_owner.append(ai)
    # map expected word -> asr index
    e2a = {}
    for e, a in pairs:
        e2a[e] = a
    # basmalah runs in ASR: a run of the four basmalah words that is not
    # strongly explained by the text (the Fatiha's 1:1 is, so it is skipped)
    best_sim = {}
    for e, a in pairs:
        s = sim(exp_words[e], got[a])
        if s > best_sim.get(a, 0.0):
            best_sim[a] = s
    basm_at = []
    i = 0
    while i < n_asr:
        if is_basmalah(got, i):
            strong = any(best_sim.get(k, 0.0) >= 0.8 for k in range(i, i + 4))
            if not strong:
                basm_at.append(i)
            i += 4
        else:
            i += 1
    # assign each ASR word to a unit
    ayah_of_asr = [None] * n_asr
    for e, a in pairs:
        ayah_of_asr[a] = exp_owner[e]
    # fill unmatched ASR words: forward-fill from previous assigned, then
    # back-fill the leading ones
    last = None
    for k in range(n_asr):
        if ayah_of_asr[k] is not None:
            last = ayah_of_asr[k]
        elif last is not None:
            ayah_of_asr[k] = last
    first = next((v for v in ayah_of_asr if v is not None), None)
    for k in range(n_asr):
        if ayah_of_asr[k] is None:
            ayah_of_asr[k] = first
        else:
            break
    units = []
    for b in basm_at:
        # basmalah belongs to the surah whose ayah 1 follows it
        nxt = None
        for k in range(b + 4, n_asr):
            if ayah_of_asr[k] is not None:
                nxt = ayah_of_asr[k]
                break
        units.append({"kind": "basmalah", "ayah": nxt, "i0": b, "i1": b + 3})
    for ai in ayah_indices:
        idx = [k for k in range(n_asr) if ayah_of_asr[k] == ai
               and not any(b <= k < b + 4 for b in basm_at)]
        if idx:
            units.append({"kind": "ayah", "ayah": ai, "i0": idx[0], "i1": idx[-1]})
    units.sort(key=lambda u: u["i0"])
    for u in units:
        if u["kind"] == "basmalah" and u["ayah"] is not None:
            u["key"] = "%03d000" % (int(q.ayah_key(u["ayah"])[:3]))
        elif u["kind"] == "ayah":
            u["key"] = q.ayah_key(u["ayah"])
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



def gap_cut2(env, hop, t_end_last, t_start_next, min_run_ms=60, rel_db=4.0, floor_db=-30.0):
    """Cut at the centre of the longest quiet run, searching outward if needed."""
    cands = []
    for a_off, b_off in ((-0.25, 0.60), (-0.45, 1.60), (-0.60, 3.00)):
        a = max(0.0, t_end_last + a_off); b = max(a + 0.05, t_start_next + b_off)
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
        if not runs:
            continue
        r = max(runs, key=lambda r: r[1] - r[0])
        cut = (i0 + (r[0] + r[1]) / 2.0) * hop
        cands.append(cut)
        if env_at(env, hop, cut) <= floor_db:
            return cut
    if cands:
        return min(cands, key=lambda c: env_at(env, hop, c))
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
