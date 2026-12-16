"""Real gap audit: a page window is suspicious when the page transcript has a time
gap > MIN_GAP AND the ayah text has >=2 words there that the transcript never
produced (so it is not a madd, which leaves no missing text).
Usage: gapaudit2.py A B [--out FILE]  (page range, inclusive)
"""
import argparse,json,os,sys
sys.path.insert(0,'/downloads/pipe')
from qdata import Quran, norm_ar
from pipe import align
ap=argparse.ArgumentParser(); ap.add_argument('a',type=int); ap.add_argument('b',type=int)
ap.add_argument('--out',default='/downloads/state/gapaudit2.json'); ap.add_argument('--min-gap',type=float,default=2.5)
a=ap.parse_args()
q=Quran()
res=json.load(open(a.out)) if os.path.exists(a.out) else {}
for p in range(a.a,a.b+1):
    key=str(p)
    if key in res: continue
    f='/tmp/asr_hisham_%03d.json'%p
    if not os.path.exists(f): continue
    d=json.load(open(f))
    e0,e1=q.page_words(p)
    exp=[norm_ar(w) for w in q.W[e0:e1]]
    got=[w['norm'] for w in d['words']]
    if not exp or not got: continue
    pairs=align(exp,got)
    m={e:g for e,g in pairs}
    out=[]
    matched_e=sorted(m)
    for i in range(len(matched_e)-1):
        elo,ehi=matched_e[i],matched_e[i+1]
        run=[k for k in range(elo+1,ehi) if k not in m]
        if len(run)<2: continue
        t0=d['words'][m[elo]]['end']; t1=d['words'][m[ehi]]['start']
        gap=t1-t0
        if gap<a.min_gap: continue
        txt=' '.join(exp[k] for k in run)
        out.append({'t0':round(t0,2),'t1':round(t1,2),'sec':round(gap,2),'n_missing':len(run),'text':txt})
    res[key]=out
json.dump(res,open(a.out,'w'),ensure_ascii=False)
tot=sum(len(v) for v in res.values())
print('pages done:',len(res),'suspect windows:',tot)
for k,v in list(res.items())[:12]:
    if v: print('p',k,v[:2])
