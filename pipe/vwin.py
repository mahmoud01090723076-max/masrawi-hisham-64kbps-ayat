"""Confirm a boundary defect by transcribing a window of the master around the cut.
Usage: python3 vwin.py --manifest M --keys k1,k2 [--pre 14] [--post 1]
For each key: cut = file start (global). Extract master audio [cut-pre, cut+post],
transcribe with word timestamps, and look for the ayah's FIRST word before the cut.
If it is heard at t < cut-0.3 -> the file starts after its first word = confirmed defect.
"""
import argparse, json, os, subprocess, sys, difflib
sys.path.insert(0,'/downloads/pipe')
from qdata import Quran, norm_ar
from faster_whisper import WhisperModel

def toks(s): return [n for n in (norm_ar(t) for t in s.split()) if n]
def best(tok, got):
    b=0.0; bi=-1
    for i,g in enumerate(got):
        r=difflib.SequenceMatcher(None,tok,g).ratio()
        if r>b: b,ri=r,i; bi=i
    return b,bi

ap=argparse.ArgumentParser()
ap.add_argument('--manifest',required=True); ap.add_argument('--keys',required=True)
ap.add_argument('--pre',type=float,default=14.0); ap.add_argument('--post',type=float,default=1.0)
ap.add_argument('--model',default='base')
a=ap.parse_args()
q=Quran(); man=json.load(open(a.manifest)); files={f['key']:f for f in man['files']}
spans={int(k):v for k,v in man['page_spans'].items()}
pages=man['pages']
m=WhisperModel(a.model,device='cpu',compute_type='int8',cpu_threads=1,download_root='/tmp/models')
for k in [x for x in a.keys.split(',') if x]:
    f=files.get(k)
    if not f: print(k,'NO_KEY'); continue
    cut=f['start']; pg=None
    for p in pages:
        s,e=spans[p]
        if s<=cut<e: pg=p; break
    if pg is None: print(k,'NO_PAGE'); continue
    local=cut-spans[pg][0]
    t0=max(0.0,local-a.pre); dur=min(local+a.post,spans[pg][1]-spans[pg][0])-t0
    src='/downloads/hp/hisham_%03d.mp3'%pg
    tmp='/tmp/win_%s.mp3'%k
    subprocess.run(['ffmpeg','-v','error','-y','-ss','%.3f'%t0,'-t','%.3f'%dur,'-i',src,'-ac','1','-ar','16000','-b:a','64k',tmp],check=True)
    segs,_=m.transcribe(tmp,language='ar',word_timestamps=True,beam_size=1,vad_filter=False,condition_on_previous_text=False)
    ws=[]
    for s in segs:
        for w in (s.words or []): ws.append((w.start+t0, norm_ar(w.word)))
    exp=toks(f.get('expected_align') or f.get('expected') or '')
    if not exp: print(k,'NO_EXP'); continue
    first=exp[0]
    hits=[(t,w) for t,w in ws if difflib.SequenceMatcher(None,first,w).ratio()>=0.7]
    last_before=[h for h in hits if local-4.0<=h[0]<local-0.3]   # only just before the cut
    verdict='OK'
    if last_before: verdict='DEFECT first word at %.2f (cut %.2f, lead %.2f)'%(last_before[-1][0],local,local-last_before[-1][0])
    print('%-8s %-55s | heard: %s'%(k,verdict,' '.join(w for _,w in ws[-8:])))
