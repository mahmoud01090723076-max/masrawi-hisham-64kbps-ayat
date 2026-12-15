"""Verify cut files: text (ASR vs mushaf), level, peak, clipping, size."""
import argparse, json, os, subprocess, sys
import numpy as np

sys.path.insert(0, "/downloads/pipe")
from pipe import asr_words, align, sim, norm_ar
from qdata import norm_ar as nz, Quran
from build import measure, clipped_samples

ISTI = {"اعوذ", "اعود", "بالله", "من", "الشيطان", "الرجيم"}
SADAQ = {"صدق", "الله", "العظيم"}


def toks(s):
    out = []
    for t in s.split():
        n = nz(t)
        if n:
            out.append(n)
    return out


def check_file(mp3, expected, allow_isti=False, allow_sadaq=False, cache_dir="/tmp/ver"):
    key = os.path.basename(mp3).replace(".mp3", "")
    cache = os.path.join(cache_dir, key + ".json")
    os.makedirs(cache_dir, exist_ok=True)
    a = asr_words(mp3, cache=cache)
    got = [w["norm"] for w in a["words"]]
    exp = toks(expected)
    pairs = align(exp, got)
    matched = len(pairs)
    # which got words are accounted for
    used = {g for _, g in pairs}
    extra = [got[j] for j in range(len(got)) if j not in used]
    allowed = set()
    if allow_isti:
        allowed |= ISTI
    if allow_sadaq:
        allowed |= SADAQ
    bad_extra = [w for w in extra if w not in allowed]
    recall = matched / len(exp) if exp else 0.0
    return {"key": key, "asr": " ".join(w["text"] for w in a["words"]),
            "expected": expected, "recall": round(recall, 3), "matched": matched,
            "exp_words": len(exp), "extra": extra, "bad_extra": bad_extra,
            "asr_dur": round(a["duration"], 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()
    man = json.load(open(args.manifest))
    q = Quran()
    rows = []
    for f in man["files"]:
        key = f["key"]
        mp3 = os.path.join(args.dir, key + ".mp3")
        if not os.path.exists(mp3) or os.path.getsize(mp3) == 0:
            rows.append({"key": key, "error": "missing or empty"})
            continue
        exp = f.get("expected")
        if f["kind"] == "basmalah":
            exp = "بِسۡمِ ٱللَّهِ ٱلرَّحۡمَٰنِ ٱلرَّحِيمِ"
        allow_isti = key == "001001"
        allow_sadaq = key == "114006"
        c = check_file(mp3, exp, allow_isti, allow_sadaq)
        m = measure(mp3)
        size = os.path.getsize(mp3)
        clip = clipped_samples(mp3)
        c.update({"lufs": m["lufs"], "tp": m["tp"], "dur": m["duration"],
                  "size": size, "clip": clip})
        c["ok"] = (c["recall"] >= 0.8 and not c["bad_extra"] and size > 0
                   and abs(m["lufs"] + 19) <= 0.15 and m["tp"] <= -1.1 and clip == 0)
        rows.append(c)
        print("%-8s recall=%.2f extra=%d size=%d I=%.1f TP=%.1f clip=%d %s"
              % (key, c["recall"], len(c["bad_extra"]), size, m["lufs"], m["tp"], clip,
                 "PASS" if c["ok"] else "FAIL"), flush=True)
        if not c["ok"]:
            print("   exp:", c["expected"])
            print("   asr:", c["asr"])
    if args.json_out:
        json.dump(rows, open(args.json_out, "w"), ensure_ascii=False, indent=1)
    npass = sum(1 for r in rows if r.get("ok"))
    print("PASS %d / %d" % (npass, len(rows)))


if __name__ == "__main__":
    main()

