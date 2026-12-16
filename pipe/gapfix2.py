"""Parent's rule: a gap is real only if the window re-transcription yields >=2
expected page words that the page transcript never produced.
Usage: gapfix2.py A B [--list gapaudit.json]"""
import argparse,json,os,subprocess,sys,difflib
sys.path.insert(0,'/downloads/pipe')
from qdata import Quran, norm_ar
from faster_whisper import WhisperModel
ap=argparse.ArgumentParser(); ap.add_argument('a',type=int); ap.add_argument('b',type=int)
ap.add_argument('--list',default='/downloads/state/gapaudit.json'); ap.add_argument('--done',default='/downloads/state/gapfix2.json')
ap.add_argument('--merge',action='store_true')
a=ap.parse_args()
aud=json.load(open(a.list)); q=Quran()
items=[(x['page'],x) for x in aud]
done=json.load(open(a.done)) if os.path.exists(a.done) else {}
m=WhisperModel('base',device='cpu',compute_type='int8',cpu_threads=1,download_root='/tmp/models')
def m2(x,y): return difflib.SequenceMatcher(None,x,y).ratio()>=0.7
for i in range(a.a,min(a.b,len(items))):
    p,w=items[i]; k='%d:%.2f'%(p,w['t0'])
    if k in done: continue
    d=json.load(open('/tmp/asr_hisham_%03d.json'%p))
    have=[x['norm'] for x in d['words']]
    e0,e1=q.page_words(p); exp=[norm_ar(x) for x in q.W[e0:e1]]
    # expected words near this window: those between the transcript words before/after
    before=[x for x in d['words'] if x['end']<=w['t0']+0.01]
    after=[x for x in d['words'] if x['start']>=w['t1']-0.01]
    nb=before[-1]['norm'] if before else None; na=after[0]['norm'] if after else None
    ib=max([j for j,x in enumerate(exp) if nb and m2(x,nb)] or [0])
    ia=min([j for j,x in enumerate(exp) if na and m2(x,na)] or [len(exp)])
    seg=exp[ib+1:ia]
    t0=max(0.0,w['t0']-0.6); dur=w['sec']+1.2
    tmp='/tmp/g2_%d.mp3'%p
    subprocess.run(['ffmpeg','-v','error','-y','-ss','%.3f'%t0,'-t','%.3f'%dur,'-i','/downloads/hp/hisham_%03d.mp3'%p,'-ac','1','-ar','16000','-b:a','64k',tmp],check=True)
    segs,_=m.transcribe(tmp,language='ar',word_timestamps=True,beam_size=1,vad_filter=False,condition_on_previous_text=False)
    ws=[]
    for s in segs:
        for x in (s.words or []): ws.append({'start':x.start+t0,'end':x.end+t0,'text':x.word,'norm':norm_ar(x.word)})
    heard=[x['norm'] for x in ws]
    new=[e for e in seg if not any(m2(e,h) for h in have) and any(m2(e,h) for h in heard)]
    rec={'page':p,'t0':w['t0'],'t1':w['t1'],'seg':' '.join(seg)[:80],'new_words':' '.join(new)[:80],'n_new':len(new),'real':len(new)>=2}
    done[k]=rec
    if rec['real'] and a.merge:
        inside=[x for x in ws if w['t0']-0.2<=(x['start']+x['end'])/2<=w['t1']+0.2]
        if inside:
            d['words']=sorted(d['words']+inside,key=lambda z:z['start'])
            json.dump(d,open('/tmp/asr_hisham_%03d.json'%p,'w'),ensure_ascii=False)
            rec['merged']=len(inside)
    if i%10==0: json.dump(done,open(a.done,'w'),ensure_ascii=False)
json.dump(done,open(a.done,'w'),ensure_ascii=False)
real=[k for k,v in done.items() if v['real']]
print('done',len(done),'real',len(real),real[:12])
