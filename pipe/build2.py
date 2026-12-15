"""Build per-ayah mp3 for one surah from page-based master pages (memory-safe).

- page-head overlap (master repeats previous page tail) is trimmed, logged as intentional_gap
- takbir "الله أكبر" after the last ayah of a surah is trimmed, logged
- cuts at pause minima, loudnorm -19 LUFS, CBR 64k
"""
import argparse, json, os, subprocess, sys
import numpy as np
sys.path.insert(0, "/downloads/pipe")
from pipe import asr_words, align, align_banded, build_units, decode, envelope, gap_cut2, env_at, norm_ar
from qdata import Quran
from build import (write_wav, normalize_wav, encode_target, clipped_samples)

SR = 22050
BITRATE = "64k"
OVL_PATH = "/downloads/state/overlaps.json"

def pagefile(p, d, pre): return "%s/%s_%03d.mp3" % (d, pre, p)

class PageAudio:
    def __init__(self, d, pre): self.d=d; self.pre=pre; self.c={}
    def get(self,p):
        if p not in self.c:
            if len(self.c) >= 2: self.c.pop(next(iter(self.c)))
            self.c[p] = decode(pagefile(p, self.d, self.pre))
        return self.c[p]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--surahs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--page-dir", default="/downloads/hp")
    ap.add_argument("--prefix", default="hisham")
    ap.add_argument("--asr-dir", default="/tmp")
    ap.add_argument("--slack", type=int, default=1)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    q = Quran()
    ovl = json.load(open(OVL_PATH)) if os.path.exists(OVL_PATH) else {}
    pa = PageAudio(args.page_dir, args.prefix)
    for s in [int(x) for x in args.surahs.split(",")]:
        sura_ayahs = q.ayahs_of_surah(s)
        p0 = min(q.pages_of_ayah(ai)[0] for ai in sura_ayahs)
        p1 = max(q.pages_of_ayah(ai)[1] for ai in sura_ayahs)
        pages = list(range(max(1, p0-args.slack), min(604, p1+args.slack)+1))
        keys = set(q.ayah_key(ai) for ai in sura_ayahs)
        if s not in (1, 9): keys.add("%03d000" % s)
        last_key = q.ayah_key(sura_ayahs[-1])
        mpath = os.path.join(args.out, "manifest-%03d.json" % s)
        if os.path.exists(mpath) and not args.force:
            print("surah %03d: manifest exists, skip" % s, flush=True); continue
        streams = {}
        for p in pages:
            c = "%s/asr_%s_%03d.json" % (args.asr_dir, args.prefix, p)
            if not os.path.exists(c): raise SystemExit("missing ASR cache page %03d" % p)
            streams[p] = json.load(open(c))
        offs = {}; ov = {}; total = 0.0
        for p in pages:
            o = 0.0
            r = ovl.get(str(p-1)) if p > 1 else None
            if r: o = min(float(r.get("overlap_end") or 0.0), 0.5*streams[p]["duration"])
            ov[p] = o; offs[p] = total
            total += streams[p]["duration"] - o
        gwords = []
        for p in pages:
            for w in streams[p]["words"]:
                gwords.append({"start": w["start"] - ov[p] + offs[p], "end": w["end"] - ov[p] + offs[p],
                               "text": w["text"], "norm": w["norm"], "page": p})
        gasr = {"path": ",".join(map(str, pages)), "duration": total, "words": gwords}
        ayahs = []
        for p in pages:
            for ai in q.ayahs_on_page(p):
                if ai not in ayahs: ayahs.append(ai)
        exp = []; owner = []
        for ai in ayahs:
            for w in q.ayah_words(ai):
                n = norm_ar(w)
                if n: exp.append(n); owner.append(ai)
        # page-chunked alignment: each master page against the text words of that
        # mushaf page (fast, bounded, and robust to small page-break differences)
        first_w = q.A[ayahs[0]]
        pairs = []
        gi = 0
        for p in pages:
            e0, e1 = q.page_words(p)
            a0 = max(0, e0 - first_w); a1 = min(len(exp), e1 - first_w)
            chunk_exp = exp[a0:a1]
            chunk_got = [w["norm"] for w in streams[p]["words"]]
            if chunk_exp and chunk_got:
                for e, a_i in align(chunk_exp, chunk_got):
                    pairs.append((a0 + e, gi + a_i))
            gi += len(chunk_got)
        matched = {}
        for e, a_i in pairs: matched[owner[e]] = matched.get(owner[e], 0) + 1
        cov = {q.ayah_key(ai): (matched.get(ai, 0), len(q.ayah_words(ai))) for ai in ayahs}
        units = build_units(q, ayahs, gasr, pairs)
        last_match = {}
        for e, a_i in pairs: last_match[owner[e]] = max(last_match.get(owner[e], -1), a_i)
        envs = []
        for p in pages:
            e, _h = envelope(decode(pagefile(p, args.page_dir, args.prefix)))
            envs.append(e[int(round(ov[p]/0.01)):])
        env = np.concatenate(envs); hop = 0.01
        cuts = [0.0]
        for k in range(1, len(units)):
            cuts.append(gap_cut2(env, hop, gwords[units[k-1]["i1"]]["end"], gwords[units[k]["i0"]]["start"]))
        cuts.append(total)
        os.makedirs(args.out, exist_ok=True)
        jpath = os.path.join(args.out, "manifest-%03d.jsonl" % s)
        done = {}
        if os.path.exists(jpath):
            for line in open(jpath):
                line = line.strip()
                if not line: continue
                try:
                    r = json.loads(line); done[r["key"]] = r
                except Exception: pass
        report = {"surah": s, "pages": pages, "total_audio": round(total, 2),
                  "page_spans": {str(p): [round(offs[p],3), round(offs[p]+streams[p]["duration"]-ov[p],3)] for p in pages},

                  "page_overlaps": {str(p): round(ov[p],3) for p in pages if ov[p] > 0}, "files": []}
        for k, u in enumerate(units):
            key = u.get("key")
            if key not in keys: continue
            if key in done and os.path.exists(os.path.join(args.out, key + ".mp3")):
                report["files"].append(done[key]); continue
            t0, t1 = cuts[k], cuts[k+1]
            removed = []
            if key == last_key:
                lm = last_match.get(u["ayah"], None)
                if lm is not None and u["i1"] > lm:
                    extra = gwords[lm+1:u["i1"]+1]
                    normed = [w["norm"] for w in extra]
                    if any("اكبر" in x for x in normed) and any("الله" in x for x in normed):
                        t_new = gap_cut2(env, hop, gwords[lm]["end"], extra[0]["start"])
                        if t_new < t1:
                            removed.append({"type": "takbir", "seconds": round(t1-t_new, 3),
                                            "text": " ".join(w["text"] for w in extra)})
                            t1 = t_new
            seg = []
            for p in pages:
                gs = offs[p]; ge = gs + (streams[p]["duration"] - ov[p])
                a, b = max(t0, gs), min(t1, ge)
                if b - a <= 0: continue
                x = pa.get(p)
                i0 = int(round((a - gs + ov[p]) * SR)); i1 = int(round((b - gs + ov[p]) * SR))
                i0 = max(0, min(i0, len(x))); i1 = max(i0, min(i1, len(x)))
                seg.append(x[i0:i1])
            seg = np.concatenate(seg, axis=0) if seg else np.zeros((0, 2), dtype=np.int16)
            if len(seg) < SR//5: raise RuntimeError("short segment %s %.3f-%.3f" % (key, t0, t1))
            wav = os.path.join(args.out, key + ".wav"); wavn = os.path.join(args.out, key + "_n.wav")
            write_wav(wav, seg)
            nt = normalize_wav(wav, wavn)
            mp3 = os.path.join(args.out, key + ".mp3")
            m = encode_target(wavn, mp3, bitrate=BITRATE)
            rec = {"key": key, "kind": u["kind"], "start": round(t0, 3), "end": round(t1, 3),
                   "dur": round(t1-t0, 3), "lufs": m["lufs"], "tp": m["tp"], "lra": m["lra"],
                   "clip": (0 if m["tp"] <= -1.0 else clipped_samples(mp3)), "norm_type": nt, "size": os.path.getsize(mp3),
                   "cut_db_start": round(env_at(env, hop, t0),1),
                   "cut_db_end": round(env_at(env, hop, t1),1),
                   "asr_coverage": cov.get(key),
                   "asr": " ".join(w["text"] for w in gwords[u["i0"]:u["i1"]+1])}
            if u["kind"] == "ayah": rec["expected"] = q.ayah_text(u["ayah"])
            if removed: rec["removed"] = removed
            os.remove(wav); os.remove(wavn)
            report["files"].append(rec)
            with open(jpath, "a") as jf: jf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print("%-8s %7.2f-%-7.2f %5.2fs I=%6.1f TP=%5.1f clip=%d %s" % (
                key, t0, t1, t1-t0, m["lufs"], m["tp"], rec["clip"],
                ("REMOVED %s" % removed) if removed else ""), flush=True)
        json.dump(report, open(mpath, "w"), ensure_ascii=False, indent=1)
        print("surah %03d: wrote %d files (pages %s) overlaps=%s" % (
            s, len(report["files"]), pages, report["page_overlaps"]), flush=True)

if __name__ == "__main__": main()
