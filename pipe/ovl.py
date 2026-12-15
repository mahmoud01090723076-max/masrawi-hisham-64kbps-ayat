"""Detect page-to-page audio overlap in the master (page N+1 repeats the tail of page N)."""
import json, os, sys
sys.path.insert(0,'/downloads/pipe')
from pipe import align, gap_cut, decode, envelope

def load(p, d='/tmp', pre='hisham'):
    return json.load(open('%s/asr_%s_%03d.json'%(d,pre,p)))

def detect(p, wp, wq, minrun=6, pad=True, page_dir='/downloads/hp', prefix='hisham'):
    tail=[w['norm'] for w in wp][-60:]; head=[w['norm'] for w in wq][:60]
    if len(tail)<minrun or len(head)<minrun: return None
    pairs=align(tail, head)
    best=[]; cur=[]
    for e,a in pairs:
        if cur and e==cur[-1][0]+1 and a==cur[-1][1]+1: cur.append((e,a))
        else: cur=[(e,a)]
        if len(cur)>len(best): best=list(cur)
    if len(best)<minrun or best[0][1]!=0: return None
    last=best[-1][1]
    end=wq[last]['end']
    if pad and last+1 < len(wq):
        try:
            x=decode('%s/%s_%03d.mp3'%(page_dir,prefix,p+1))
            env,hop=envelope(x)
            end=gap_cut(env,hop,wq[last]['end'],wq[last+1]['start'])
        except Exception:
            pass
    return {'page':p,'next':p+1,'n_words':len(best),'overlap_end':round(end,3),
            'repeated_text':' '.join(w['text'] for w in wq[:last+1])}

def main():
    out='/downloads/state/overlaps.json'
    ov=json.load(open(out)) if os.path.exists(out) else {}
    for p in range(1,604):
        if str(p) in ov: continue
        try:
            wp=load(p); wq=load(p+1)
        except FileNotFoundError:
            continue
        r=detect(p, wp['words'], wq['words'])
        ov[str(p)]=r
        if r: print('overlap p%03d->%03d %.2fs %d words: %s'%(p,p+1,r['overlap_end'],r['n_words'],r['repeated_text'][:70]),flush=True)
    json.dump(ov,open(out,'w'),ensure_ascii=False,indent=1)
    print('overlaps found:',sum(1 for v in ov.values() if v),'of',len(ov),flush=True)
if __name__=='__main__': main()
