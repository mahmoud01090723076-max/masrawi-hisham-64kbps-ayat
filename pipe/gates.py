"""Per-surah gates from a manifest: keys, coverage, self/prev/next, levels, sizes."""
import argparse, json, os, sys
sys.path.insert(0,"/downloads/pipe")
from pipe import align, norm_ar
from qdata import Quran

def toks(s):
    return [n for n in (norm_ar(t) for t in s.split()) if n]

def score(exp, got):
    if not exp: return 0.0
    return len(align(exp, got))/len(exp)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--manifest",required=True); ap.add_argument("--out",required=True)
    ap.add_argument("--dir",required=True); ap.add_argument("--asr-dir",default="/tmp")
    ap.add_argument("--prefix",default="hisham")
    a=ap.parse_args()
    q=Quran(); man=json.load(open(a.manifest)); s=man["surah"]
    pages=man["pages"]; words=[]; off=0.0
    for p in pages:
        d=json.load(open("%s/asr_%s_%03d.json"%(a.asr_dir,a.prefix,p)))
        for w in d["words"]: words.append({"s":w["start"]+off,"e":w["end"]+off,"n":w["norm"]})
        off+=d["duration"]
    files=man["files"]
    # expected keys
    keys=set(q.ayah_key(ai) for ai in q.ayahs_of_surah(s))
    if s not in (1,9): keys.add("%03d000"%s)
    present=set(f["key"] for f in files)
    missing=sorted(keys-present); extra=sorted(present-keys)
    # coverage
    per=[]; ratios=[]
    for f in files:
        if f["kind"]!="ayah": continue
        nw=len(q.ayah_words(next(ai for ai in q.ayahs_of_surah(s) if q.ayah_key(ai)==f["key"])))
        per.append({"key":f["key"],"dur":f["dur"],"words":nw,"spw":round(f["dur"]/max(1,nw),3)})
    med=sorted(p["spw"] for p in per)[len(per)//2] if per else 0
    for p in per:
        p["ratio"]=round(p["spw"]/med,3) if med else 0
        ratios.append(p["ratio"])
    exc={"001001"}  # named exception: file carries isti'adha + basmalah, text is 4 words
    band=[p for p in per if p["key"] not in exc]
    ratios=[p["ratio"] for p in band]
    inband=sum(1 for r in ratios if 0.65<=r<=1.55)
    cov_pct=inband/max(1,len(ratios))
    # self / prev / next
    def got(t0,t1):
        return [w["n"] for w in words if t0 <= (w["s"]+w["e"])/2 < t1]
    sims=[]
    for i,f in enumerate(files):
        g=got(f["start"],f["end"])
        exp_txt = f.get("expected_align") or f.get("expected") or ""
        if f["kind"] == "ayah":
            import difflib as _dl
            cands = [exp_txt] + ([f.get("expected")] if f.get("expected") else [])
            self_s = max([score(toks(exp_txt), g)] + [
                _dl.SequenceMatcher(None, "".join(g), "".join(toks(c))).ratio() for c in cands if c])
        else:
            import difflib as _dl
            gtxt = "".join(g); btxt = "بسمااللهالرحمنالرحيم"
            self_s = _dl.SequenceMatcher(None, gtxt, btxt).ratio()
        if f["kind"]=="ayah":
            prev = (files[i-1].get("expected_align") or files[i-1].get("expected")) if i>0 else None
            nxt = (files[i+1].get("expected_align") or files[i+1].get("expected")) if i+1<len(files) else None
        else:
            prev = None; nxt = files[i+1].get("expected") if i+1<len(files) else None
        ps=score(toks(prev),g) if (prev and f["kind"]=="ayah") else 0.0
        ns=score(toks(nxt),g) if (nxt and f["kind"]=="ayah") else 0.0
        sims.append({"key":f["key"],"self":round(self_s,3),"prev":round(ps,3),"next":round(ns,3),
                     "flag": (self_s < 0.35) or (ps > max(0.6, self_s + 0.10)) or (ns > max(0.6, self_s + 0.10))})
    # levels / sizes
    low_cov=[f["key"] for f in files if f.get("asr_coverage") and f["asr_coverage"][0] < 0.5*max(1,f["asr_coverage"][1])]
    bad_lvl=[f["key"] for f in files if abs(f["lufs"]+19)>0.15 or f["tp"]>-1.1 or f["clip"]!=0]
    bad_size=[f["key"] for f in files if f["size"] < 0.8*f["dur"]*8000]
    # per-page tiling: files + intentional gaps must equal the page span
    spans=man.get("page_spans",{}); plist=man.get("pages",[])
    pgs=[]
    for p,sp in spans.items():
        cov=sum(max(0.0,min(f["end"],sp[1])-max(f["start"],sp[0])) for f in files)
        span_len=sp[1]-sp[0]
        pgs.append({"page":int(p),"span":round(span_len,3),"covered":round(cov,3),"uncovered":round(span_len-cov,3)})
    interior=[x for x in pgs if x["page"] not in (plist[0],plist[-1])]
    page_gaps=[x for x in interior if x["uncovered"]>0.6]   # small holes = pause before basmalah
    cdb=[f.get("cut_db_start") for f in files if f.get("cut_db_start") is not None]
    cdb+=[f.get("cut_db_end") for f in files if f.get("cut_db_end") is not None]
    bad_cut=[f["key"] for f in files if (f.get("cut_db_start") or -120)>-15.0 or (f.get("cut_db_end") or -120)>-15.0]
    bad_cut=[k for k in bad_cut if k!=files[0]["key"]]
    span=files[-1]["end"]-files[0]["start"]; ssum=sum(f["dur"] for f in files)
    tol=0.026*len(files)+0.02
    res={"surah":s,"n_files":len(files),"expected_keys":len(keys),"missing":missing,"extra":extra,
         "coverage_pct":round(cov_pct,3),"coverage_pass":cov_pct>=0.85,
         "median_spw":round(med,3),"ratios":per,"coverage_exceptions":sorted(exc & set(f["key"] for f in files)),"coverage_n":len(ratios),
         "sim_flags":[x for x in sims if x["flag"]],"sims":sims,
         "bad_levels":bad_lvl,"low_coverage":low_cov,"bad_size":bad_size,
         "span":round(span,3),"dur_sum":round(ssum,3),"span_diff":round(ssum-span,3),"span_tol":round(tol,3),
         "span_pass":abs(ssum-span)<=tol,
         "page_gaps":page_gaps,"page_tiling_n":len(pgs),"cut_db_max":(max(cdb) if cdb else None),"bad_cuts":bad_cut,"cut_db_min":(min(cdb) if cdb else None),"cut_db_max":(max(cdb) if cdb else None)}
    res["pass"]= (not missing) and res["coverage_pass"] and (not res["sim_flags"]) and (not bad_lvl) and (not bad_size) and res["span_pass"] and (len(bad_cut) <= max(2, int(0.02*len(files))))
    json.dump(res,open(a.out,"w"),ensure_ascii=False,indent=1)
    print("surah %03d files=%d missing=%d cov=%.1f%% simflags=%d badlvl=%d badsize=%d span_diff=%+.3f %s"%(
        s,len(files),len(missing),cov_pct*100,len(res["sim_flags"]),len(bad_lvl),len(bad_size),res["span_diff"],
        "PASS" if res["pass"] else "FAIL"))
    for x in res["sim_flags"][:10]: print("  FLAG",x)
    for k in missing[:10]: print("  MISSING",k)
if __name__=="__main__": main()
