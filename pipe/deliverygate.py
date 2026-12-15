"""Final delivery gate for a per-ayah mushaf repo."""
import argparse, hashlib, json, os, subprocess, sys
sys.path.insert(0, "/downloads/pipe")
from qdata import Quran

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sample", type=int, default=50)
    a = ap.parse_args()
    q = Quran()
    files = sorted(f for f in os.listdir(a.dir) if f.endswith(".mp3"))
    keys = set(f[:-4] for f in files)
    res = {"dir": a.dir, "n_files": len(files), "expected_total": 6348}
    # per-surah key check
    per = []; problems = []
    for s in range(1, 115):
        ay = len(q.ayahs_of_surah(s))
        need = set("%03d%03d" % (s, i) for i in range(1, ay + 1))
        if s not in (1, 9): need.add("%03d000" % s)
        have = set(k for k in keys if k.startswith("%03d" % s))
        miss = sorted(need - have); extra = sorted(have - need)
        per.append({"surah": s, "ayahs": ay, "need": len(need), "have": len(have),
                    "missing": miss[:5], "extra": extra[:5]})
        if miss or extra: problems.append({"surah": s, "missing": miss, "extra": extra})
    res["per_surah_problems"] = problems
    res["surah_count_ok"] = not problems
    # zero byte + duplicates
    zero = [f for f in files if os.path.getsize(os.path.join(a.dir, f)) == 0]
    res["zero_byte"] = zero
    md5 = {}
    dups = []
    for f in files:
        h = hashlib.md5(open(os.path.join(a.dir, f), "rb").read()).hexdigest()
        if h in md5: dups.append((md5[h], f))
        md5[h] = f
    res["duplicate_pairs"] = dups[:20]
    res["n_duplicate_pairs"] = len(dups)
    # level sample
    import random
    random.seed(7)
    samp = random.sample(files, min(a.sample, len(files)))
    rows = []
    for f in samp:
        p = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", os.path.join(a.dir, f),
                            "-af", "volumedetect", "-f", "null", "-"], capture_output=True, text=True)
        mean = peak = None
        for line in p.stderr.splitlines():
            if "mean_volume:" in line: mean = float(line.split("mean_volume:")[1].split("dB")[0])
            if "max_volume:" in line: peak = float(line.split("max_volume:")[1].split("dB")[0])
        rows.append({"key": f, "mean": mean, "peak": peak})
    res["level_sample"] = rows
    res["level_mean_range"] = [min(r["mean"] for r in rows if r["mean"] is not None),
                               max(r["mean"] for r in rows if r["mean"] is not None)]
    res["level_peak_max"] = max(r["peak"] for r in rows if r["peak"] is not None)
    res["pass"] = (len(files) == 6348 and not problems and not zero
                   and not dups and res["level_peak_max"] < -0.1)
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)
    print("files=%d expected=6348 surah_ok=%s zero=%d dups=%d mean=%s peak_max=%s PASS=%s" % (
        len(files), res["surah_count_ok"], len(zero), len(dups), res["level_mean_range"],
        res["level_peak_max"], res["pass"]))

if __name__ == "__main__":
    main()
