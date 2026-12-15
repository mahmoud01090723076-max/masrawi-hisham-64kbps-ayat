"""Build per-ayah mp3 files from page-based master pages.

Usage:
  python3 build.py --pages 1 --keys 001001-001007 --out /downloads/out
  python3 build.py --pages 603,604 --surahs 114 --out /downloads/out

Handles ayahs that straddle a page boundary by concatenating the tail of one
page with the head of the next.
"""
import argparse, json, os, subprocess, sys, wave
import numpy as np

sys.path.insert(0, "/downloads/pipe")
from pipe import (Quran, asr_words, align, build_units, decode, envelope,
                  gap_cut, norm_ar, sim)
from qdata import norm_ar as nz

SR = 22050
BITRATE = "64k"
TARGET_I = -19.0
TARGET_TP = -1.5



def _json_block(txt):
    i = txt.rindex("{")
    depth = 0
    for k in range(i, len(txt)):
        if txt[k] == "{":
            depth += 1
        elif txt[k] == "}":
            depth -= 1
            if depth == 0:
                return json.loads(txt[i:k + 1])
    raise ValueError("no json")


def write_wav(path, x, sr=SR):
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(x.astype(np.int16).tobytes())


def normalize_wav(wav_in, wav_out):
    """Two-pass loudnorm (linear) into a normalised wav."""
    p1 = subprocess.run(["ffmpeg", "-v", "info", "-nostats", "-i", wav_in, "-af",
                         "loudnorm=I=%g:TP=%g:LRA=11:print_format=json" % (TARGET_I, TARGET_TP),
                         "-f", "null", "-"], capture_output=True, text=True)
    m = _json_block(p1.stderr)
    flt = ("loudnorm=I=%g:TP=%g:LRA=11:measured_I=%s:measured_TP=%s:measured_LRA=%s:"
           "measured_thresh=%s:offset=%s:linear=true" % (
               TARGET_I, TARGET_TP, m["input_i"], m["input_tp"], m["input_lra"],
               m["input_thresh"], m["target_offset"]))
    p2 = subprocess.run(["ffmpeg", "-v", "info", "-nostats", "-y", "-i", wav_in, "-af", flt,
                         "-ar", str(SR), "-ac", "2", "-c:a", "pcm_s16le", wav_out],
                        capture_output=True, text=True)
    if p2.returncode:
        raise RuntimeError(p2.stderr[-800:])
    try:
        return _json_block(p2.stderr).get("normalization_type")
    except Exception:
        return None


def encode_mp3(wav_in, mp3_out, bitrate=BITRATE):
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", wav_in, "-ar", str(SR), "-ac", "2",
                        "-c:a", "libmp3lame", "-b:a", bitrate, mp3_out],
                       capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-800:])


def scale_wav(wav_in, wav_out, gain_db):
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", wav_in, "-af",
                        "volume=%.3fdB" % gain_db, "-c:a", "pcm_s16le", wav_out],
                       capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-800:])


def encode_target(wav_norm, mp3_out, bitrate=BITRATE, tol=0.08, iters=3):
    """Encode and nudge the level until the mp3 measures TARGET_I."""
    cur = wav_norm
    tmp = wav_norm.replace(".wav", "_g.wav")
    for it in range(iters):
        encode_mp3(cur, mp3_out, bitrate)
        m = measure(mp3_out)
        d = TARGET_I - m["lufs"]
        if abs(d) <= tol:
            if cur != wav_norm and os.path.exists(tmp):
                os.remove(tmp)
            return m
        if it == iters - 1:
            return m
        src = wav_norm if cur == wav_norm else cur
        scale_wav(src, tmp, d)
        cur = tmp
    return m


def measure(mp3):
    p = subprocess.run(["ffmpeg", "-v", "info", "-nostats", "-i", mp3, "-af",
                        "loudnorm=I=-19:TP=-1.5:print_format=json", "-f", "null", "-"],
                       capture_output=True, text=True)
    m = _json_block(p.stderr)
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                "-of", "csv=p=0", mp3], capture_output=True, text=True).stdout.strip())
    return {"lufs": float(m["input_i"]), "tp": float(m["input_tp"]),
            "lra": float(m["input_lra"]), "duration": round(dur, 3),
            "thresh": float(m["input_thresh"])}


def clipped_samples(mp3):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", mp3, "-f", "s16le", "-ac", "2",
                          "-ar", str(SR), "-"], capture_output=True).stdout
    x = np.frombuffer(raw, dtype=np.int16)
    return int((np.abs(x.astype(np.int32)) >= 32767).sum())


def parse_keys(s):
    out = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            su, a1 = int(a[:3]), int(a[3:])
            su2, b1 = int(b[:3]), int(b[3:])
            for ay in range(a1, b1 + 1):
                out.append("%03d%03d" % (su, ay))
        else:
            out.append(part)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", required=True)
    ap.add_argument("--keys", default=None)
    ap.add_argument("--surahs", default=None)
    ap.add_argument("--page-dir", default="/downloads")
    ap.add_argument("--prefix", default="shuba")
    ap.add_argument("--out", default="/downloads/out")
    ap.add_argument("--bitrate", default=BITRATE)
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()

    pages = [int(p) for p in args.pages.split(",")]
    q = Quran()
    keys = set(parse_keys(args.keys)) if args.keys else set()
    if args.surahs:
        for s in [int(x) for x in args.surahs.split(",")]:
            for ai in q.ayahs_of_surah(s):
                keys.add(q.ayah_key(ai))
            if s not in (1, 9):
                keys.add("%03d000" % s)
    os.makedirs(args.out, exist_ok=True)

    # --- audio + ASR per page, global timeline
    streams, offsets, total = [], [], 0.0
    for p in pages:
        mp3 = "%s/%s_%03d.mp3" % (args.page_dir, args.prefix, p)
        a = asr_words(mp3, cache="/tmp/asr_%s_%03d.json" % (args.prefix, p))
        streams.append(a)
        offsets.append(total)
        total += a["duration"]

    # --- expected words: every ayah on the covering pages (constrains the DP)
    ayahs = []
    for p in pages:
        for ai in q.ayahs_on_page(p):
            if ai not in ayahs:
                ayahs.append(ai)
    exp, owner = [], []
    for ai in ayahs:
        for w in q.ayah_words(ai):
            exp.append(norm_ar(w))
            owner.append(ai)

    # --- one global ASR stream
    gwords = []
    for a, off in zip(streams, offsets):
        for w in a["words"]:
            gwords.append({"start": w["start"] + off, "end": w["end"] + off,
                           "text": w["text"], "norm": w["norm"]})
    gasr = {"path": ",".join(str(p) for p in pages), "duration": total, "words": gwords}

    pairs = align(exp, [w["norm"] for w in gwords])
    matched = {}
    for e, a_i in pairs:
        matched[owner[e]] = matched.get(owner[e], 0) + 1
    cov = {q.ayah_key(ai): (matched.get(ai, 0), len(q.ayah_words(ai))) for ai in ayahs}

    units = build_units(q, ayahs, gasr, pairs)

    # --- envelope over the concatenated audio for pause-centred cuts
    xs = [decode("%s/%s_%03d.mp3" % (args.page_dir, args.prefix, p)) for p in pages]
    x = np.concatenate(xs, axis=0)
    env, hop = envelope(x)
    cuts = []
    words = gwords
    starts = [words[u["i0"]]["start"] for u in units]
    ends = [words[u["i1"]]["end"] for u in units]
    cuts.append(0.0)
    for k in range(1, len(units)):
        cuts.append(gap_cut(env, hop, ends[k - 1], starts[k]))
    cuts.append(total)

    report = {"pages": pages, "total_audio": round(total, 2), "files": []}
    for k, u in enumerate(units):
        key = u.get("key")
        if key not in keys:
            continue
        t0, t1 = cuts[k], cuts[k + 1]
        seg = x[int(round(t0 * SR)):int(round(t1 * SR))]
        if len(seg) < SR // 5:
            raise RuntimeError("segment too short for %s: %.3f-%.3f" % (key, t0, t1))
        wav = os.path.join(args.out, key + ".wav")
        wav_n = os.path.join(args.out, key + "_n.wav")
        write_wav(wav, seg)
        ntype = normalize_wav(wav, wav_n)
        mp3 = os.path.join(args.out, key + ".mp3")
        m = encode_target(wav_n, mp3, bitrate=args.bitrate)
        rec = {"key": key, "kind": u["kind"], "start": round(t0, 3),
               "end": round(t1, 3), "dur": round(t1 - t0, 3),
               "lufs": m["lufs"], "tp": m["tp"], "lra": m["lra"],
               "clip": clipped_samples(mp3), "norm_type": ntype,
               "asr_coverage": cov.get(key),
               "text": (" ".join(w["text"] for w in words[u["i0"]:u["i1"] + 1]))}
        if u["kind"] == "ayah":
            rec["expected"] = q.ayah_text(u["ayah"])
        os.remove(wav)
        os.remove(wav_n)
        report["files"].append(rec)
        print("%-8s %6.2f-%-6.2f %5.2fs I=%6.1f TP=%5.1f clip=%d %s"
              % (key, t0, t1, t1 - t0, m["lufs"], m["tp"], rec["clip"], ntype or ""), flush=True)

    json.dump(report, open(os.path.join(args.out, "manifest.json"), "w"),
              ensure_ascii=False, indent=1)
    print("wrote", len(report["files"]), "files to", args.out)


if __name__ == "__main__":
    main()
