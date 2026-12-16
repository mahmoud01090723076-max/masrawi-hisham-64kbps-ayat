"""Re-transcribe the suspect gap windows of master pages with base and merge the
recovered words back into the page transcript. Resumable.
Usage: gapfix.py A B   (index range into the suspect list)
"""
import argparse,json,os,subprocess,sys,difflib
sys.path.insert(0,'/downloads/pipe')
from qdata import norm_ar
from faster_whisper import WhisperModel
ap=argparse.ArgumentParser(); ap.add_argument('a',type=int); ap.add_argument('b',type=int)
ap.add_argument('--list',default='/downloads/state/gapaudit2.json'); ap.add_argument('--done',default='/downloads/state/gapfix.json')
a=ap.parse_args()
aud=json.load(open(a.list))
items=[]
for p,ws in sorted(aud.items(), key=lambda x:int(x[0])):
    for w in ws: items.append((int(p),w))
done=json.load(open(a.done)) if os.path.exists(a.done) else {}
m=WhisperModel('base',device='cpu',compute_type='int8',cpu_threads=1,download_root='/tmp/models')
def score(exp,got):
    if not exp: return 0.0
    hit=0; j=0
    for e in exp:
        b=0.0; bi=-1
        for k in range(j,min(len(got),j+5)):
            r=difflib.SequenceMatcher(None,e,got[k]).ratio()
            if r>b: b,bi=r,k
        if b>=0.7: hit+=1; j=bi+1
    return hit/len(exp)
changed=set()
for i in range(a.a,min(a.b,len(items))):
    p,w=items[i]
    k='%d:%.2f'%(p,w['t0'])
    if k in done: continue
    src='/downloads/hp/hisham_%03d.mp3'%p
    t0=max(0.0,w['t0']-0.6); dur=w['sec']+1.2
    tmp='/tmp/gf_%d.mp3'%p
    subprocess.run(['ffmpeg','-v','error','-y','-ss','%.3f'%t0,'-t','%.3f'%dur,'-i',src,'-ac','1','-ar','16000','-b:a','64k',tmp],check=True)
    segs,_=m.transcribe(tmp,language='ar',word_timestamps=True,beam_size=1,vad_filter=False,condition_on_previous_text=False)
    ws=[]
    for s in segs:
        for x in (s.words or []): ws.append({'start':x.start+t0,'end':x.end+t0,'text':x.word,'norm':norm_ar(x.word)})
    exp=w['text'].split()
    sc=score(exp,[x['norm'] for x in ws])
    done[k]={'page':p,'t0':w['t0'],'t1':w['t1'],'exp':w['text'],'score':round(sc,2),
             'heard':' '.join(x['norm'] for x in ws)[:120]}
    if sc>=0.6 and ws:
        f='/tmp/asr_hisham_%03d.json'%p
        d=json.load(open(f))
        inside=[x for x in ws if w['t0']-0.2 <= (x['start']+x['end'])/2 <= w['t1']+0.2]
        if inside:
            allw=d['words']+[{'start':x['start'],'end':x['end'],'text':x['text'],'norm':x['norm']} for x in inside]
            d['words']=sorted(allw,key=lambda z:z['start'])
            json.dump(d,open(f,'w'),ensure_ascii=False)
            changed.add(p); done[k]['merged']=len(inside)
    if i%10==0: json.dump(done,open(a.done,'w'),ensure_ascii=False)
json.dump(done,open(a.done,'w'),ensure_ascii=False)
print('processed',len(done),'changed pages',len(changed),sorted(changed)[:20])
