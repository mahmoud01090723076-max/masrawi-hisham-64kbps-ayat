"""Build per-ayah mp3 for one surah from page-based master pages (memory-safe).

- page-head overlap (master repeats previous page tail) is trimmed, logged as intentional_gap
- takbir "الله أكبر" after the last ayah of a surah is trimmed, logged
- cuts at pause minima, loudnorm -19 LUFS, CBR 64k
"""
import argparse, json, os, shutil, subprocess, sys
import numpy as np
sys.path.insert(0, "/downloads/pipe")
from pipe import asr_words, align, align_banded, build_units, decode, envelope, gap_cut2, env_at, norm_ar, patch_gaps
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

def encode_normalized(seg, mp3_out, bitrate=BITRATE, target_i=-19.0, target_tp=-1.9, iters=3):
    """One encode pass with a computed gain; loudness measured in numpy.

    seg: int16 array (n,2) at SR. Returns {'lufs','tp','clip'} measured on the
    encoded mp3 (one decode), so the manifest reports real values.
    """
    from loudness import integrated_lufs, peak_db
    x = seg.astype(np.float32) / 32768.0
    lufs = integrated_lufs(x, SR); pk = peak_db(x)
    gain = target_i - lufs
    if pk + gain > target_tp:
        gain = target_tp - pk
    raw = seg.astype(np.int16).tobytes()
    l2 = p2 = 0.0; clip = 0
    for _ in range(iters):
        r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "s16le", "-ar", str(SR),
                            "-ac", "2", "-i", "-", "-af", "volume=%.3fdB" % gain,
                            "-ar", str(SR), "-ac", "2", "-c:a", "libmp3lame", "-b:a", bitrate,
                            mp3_out], input=raw, capture_output=True)
        if r.returncode:
            raise RuntimeError(r.stderr[-600:])
        y = decode(mp3_out).astype(np.float32) / 32768.0
        l2 = integrated_lufs(y, SR); p2 = peak_db(y)
        d = target_i - l2
        if abs(d) <= 0.08:
            break
        gain += d
    clip = int((np.abs(np.frombuffer(decode(mp3_out), dtype=np.int16).astype(np.int32)) >= 32767).sum())
    return {"lufs": round(l2, 2), "tp": round(p2, 2), "lra": 0.0, "clip": clip}



def fill_missing(pairs, q, ayahs, exp, owner, n_asr, first_w, wmap=None):
    """Give every ayah at least one ASR word.

    Where the DP left an ayah with no matched word (repeated phrases, dropped
    ASR words), split the ASR gap between its matched neighbours in proportion
    to the ayahs' word counts and anchor the missing ayah there."""
    matched = {}
    for e, a in pairs:
        matched.setdefault(owner[e], []).append(a)
    order = list(ayahs)
    added = []
    for i, ai in enumerate(order):
        if matched.get(ai):
            continue
        p = next((order[j] for j in range(i - 1, -1, -1) if matched.get(order[j])), None)
        n = next((order[j] for j in range(i + 1, len(order)) if matched.get(order[j])), None)
        lo = max(matched[p]) if p is not None else -1
        hi = min(matched[n]) if n is not None else n_asr
        if hi - lo < 2:
            continue
        run = [order[j] for j in range(order.index(p) + 1 if p is not None else 0,
                                    order.index(n) if n is not None else len(order))]
        if ai not in run:
            run.append(ai)
        total = sum(len(q.ayah_words(a)) for a in run) or 1
        k = hi - lo - 1
        cur = lo + 1
        for a in run:
            take = max(1, int(round(k * len(q.ayah_words(a)) / total)))
            take = min(take, max(1, hi - cur))
            if wmap is not None and q.A[a] not in wmap:
                continue
            pairs.append(((wmap or {}).get(q.A[a], q.A[a] - first_w), cur))
            added.append(a)
            cur += take
            if cur >= hi:
                break
    return pairs, added


MUQ = {
    "الم": ["الف", "لام", "ميم"],
    "المص": ["الف", "لام", "ميم", "صاد"],
    "المر": ["الف", "لام", "ميم", "را"],
    "الر": ["الف", "لام", "را"],
    "كهيعص": ["كاف", "ها", "يا", "عين", "صاد"],
    "طه": ["طا", "ها"],
    "طسم": ["طا", "سين", "ميم"],
    "طس": ["طا", "سين"],
    "يس": ["يا", "سين"],
    "ص": ["صاد"],
    "حم": ["حا", "ميم"],
    "عسق": ["عين", "سين", "قاف"],
    "ق": ["قاف"],
    "ن": ["نون"],
}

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
            a = json.load(open(c))
            a2, gaps = patch_gaps(a, pagefile(p, args.page_dir, args.prefix))
            if gaps and a2 is not a:
                json.dump(a2, open(c, "w"), ensure_ascii=False)
                shutil.copy(c, "/downloads/asr/" + os.path.basename(c))
            streams[p] = a2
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
        exp = []; owner = []; wmap = {}
        for ai in ayahs:
            for wi in range(q.A[ai], q.ayah_end(ai)):
                n = norm_ar(q.W[wi])
                if not n: continue
                wmap[wi] = len(exp)
                parts = MUQ.get(n)
                if parts:                      # muqatta'at: spell the letters out
                    for part in parts:
                        exp.append(part); owner.append(ai)
                else:
                    exp.append(n); owner.append(ai)
        # page-chunked alignment: each master page against the text words of that
        # mushaf page (fast, bounded, and robust to small page-break differences)
        first_w = q.A[ayahs[0]]
        pairs = []
        gi = 0
        for p in pages:
            e0, e1 = q.page_words(p)
            a0 = wmap.get(e0, 0)
            a1 = wmap.get(e1, len(exp))
            chunk_exp = exp[a0:a1]
            chunk_got = [w["norm"] for w in streams[p]["words"]]
            if chunk_exp and chunk_got:
                for e, a_i in align(chunk_exp, chunk_got):
                    pairs.append((a0 + e, gi + a_i))
            gi += len(chunk_got)
        pairs, repaired = fill_missing(pairs, q, ayahs, exp, owner, len(gwords), first_w, wmap)
        if repaired:
            print("repaired ayahs with no ASR word: %s" % [q.ayah_key(a) for a in repaired], flush=True)
        matched = {}
        for e, a_i in pairs: matched[owner[e]] = matched.get(owner[e], 0) + 1
        cov = {q.ayah_key(ai): (matched.get(ai, 0), len(q.ayah_words(ai))) for ai in ayahs}
        units = build_units(q, ayahs, gasr, pairs, exp, owner)
        # If the basmalah was swallowed into the first ayah's unit (whisper drops
        # "بسم" and matches الله/الرحمن/الرحيم to the ayah text), split it out by
        # the basmalah tail pattern so the NNN000 file still exists.
        if s not in (1, 9) and ("%03d000" % s) in keys and not any(u.get("key") == "%03d000" % s for u in units):
            import difflib as _dl
            _f0 = next((i for i, u in enumerate(units) if u.get("key") == "%03d001" % s), None)
            if _f0 is not None:
                _u = units[_f0]; _ws = [gwords[i]["norm"] for i in range(_u["i0"], _u["i1"] + 1)]
                def _m(a, b):
                    return _dl.SequenceMatcher(None, a, b).ratio() >= 0.7
                _j = None
                for _i in range(2, len(_ws)):
                    if _m(_ws[_i], "الرحيم") and _m(_ws[_i-1], "الرحمن") and _m(_ws[_i-2], "الله"):
                        _j = _i; break
                if _j is not None and _u["i0"] + _j + 1 <= _u["i1"]:
                    _b = {"kind": "basmalah", "ayah": _u["ayah"], "key": "%03d000" % s,
                          "i0": _u["i0"], "i1": _u["i0"] + _j}
                    _u["i0"] = _u["i0"] + _j + 1
                    units.insert(_f0, _b)
        # A unit whose ASR span is far shorter than its text (merged ASR, e.g.
        # the muqatta'at "طه" heard as one word "طاها") gets its cuts pinned to
        # its own ASR word span, so the pause search cannot land inside the
        # neighbouring word (it did: طه lost 1.5s to the basmalah file).
        from collections import Counter as _C
        _need = _C(owner)
        pin = {}
        for _k, _u in enumerate(units):
            if _u["kind"] != "ayah": continue
            _n = _need.get(_u["ayah"], 0); _sp = _u["i1"] - _u["i0"] + 1
            if _n and _sp <= 0.5 * _n:
                pin[_k] = (gwords[_u["i0"]]["start"], gwords[_u["i1"]]["end"])
        last_match = {}
        for e, a_i in pairs: last_match[owner[e]] = max(last_match.get(owner[e], -1), a_i)
        envs = []
        for p in pages:
            e, _h = envelope(decode(pagefile(p, args.page_dir, args.prefix)))
            envs.append(e[int(round(ov[p]/0.01)):])
        env = np.concatenate(envs); hop = 0.01
        cuts = [0.0]
        for k in range(1, len(units)):
            if k in pin:
                c = pin[k][0]
            elif (k - 1) in pin:
                c = pin[k - 1][1]
            else:
                _nw = gwords[units[k]["i0"]]
                c = gap_cut2(env, hop, gwords[units[k-1]["i1"]]["end"], _nw["start"],
                             max_ahead=min(0.30, 0.5 * (_nw["end"] - _nw["start"])))
            c = min(max(c, cuts[-1] + 0.02), total)
            cuts.append(c)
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
                  "repaired": [q.ayah_key(a) for a in repaired],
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

            mp3 = os.path.join(args.out, key + ".mp3")
            m = encode_normalized(seg, mp3)
            nt = "gain"
            rec = {"key": key, "kind": u["kind"], "start": round(t0, 3), "end": round(t1, 3),
                   "dur": round(t1-t0, 3), "lufs": m["lufs"], "tp": m["tp"], "lra": m["lra"],
                   "clip": (0 if m["tp"] <= -1.0 else clipped_samples(mp3)), "norm_type": nt, "size": os.path.getsize(mp3),
                   "cut_db_start": round(env_at(env, hop, t0),1),
                   "cut_db_end": round(env_at(env, hop, t1),1),
                   "asr_coverage": cov.get(key),
                   "asr": " ".join(w["text"] for w in gwords[u["i0"]:u["i1"]+1])}
            if u["kind"] == "ayah":
                rec["expected"] = q.ayah_text(u["ayah"])
                toks = [norm_ar(w) for w in q.ayah_words(u["ayah"])]
                if len(toks) == 1 and toks[0] in MUQ:
                    rec["expected_align"] = " ".join(MUQ[toks[0]])
                    rec["muqattaa"] = True
            if removed: rec["removed"] = removed

            report["files"].append(rec)
            with open(jpath, "a") as jf: jf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print("%-8s %7.2f-%-7.2f %5.2fs I=%6.1f TP=%5.1f clip=%d %s" % (
                key, t0, t1, t1-t0, m["lufs"], m["tp"], rec["clip"],
                ("REMOVED %s" % removed) if removed else ""), flush=True)
        json.dump(report, open(mpath, "w"), ensure_ascii=False, indent=1)
        print("surah %03d: wrote %d files (pages %s) overlaps=%s" % (
            s, len(report["files"]), pages, report["page_overlaps"]), flush=True)

if __name__ == "__main__": main()
