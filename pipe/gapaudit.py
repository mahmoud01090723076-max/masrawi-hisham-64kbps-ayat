"""Find windows inside master pages where the page transcript has a gap > GAP but
the audio is not silent (speech that whisper dropped)."""
import json,glob,subprocess,sys,os
GAP=float(sys.argv[1]) if len(sys.argv)>1 else 2.5
THR=float(sys.argv[2]) if len(sys.argv)>2 else -45.0
def vol(path,ss,t):
    r=subprocess.run(['ffmpeg','-hide_banner','-ss','%.3f'%ss,'-t','%.3f'%t,'-i',path,
                      '-af','volumedetect','-f','null','-'],capture_output=True,text=True)
    out=r.stderr
    mean=None
    for line in out.splitlines():
        if 'mean_volume' in line:
            try: mean=float(line.split('mean_volume:')[1].split('dB')[0])
            except: pass
    return mean
res=[]
for f in sorted(glob.glob('/tmp/asr_hisham_*.json')):
    p=int(os.path.basename(f)[11:14])
    d=json.load(open(f)); ws=d['words']; dur=d['duration']
    src='/downloads/hp/hisham_%03d.mp3'%p
    prev=0.0
    for w in ws+[{'start':dur,'end':dur}]:
        g0,g1=prev,w['start']
        if g1-g0>GAP:
            m=vol(src,g0,g1-g0)
            if m is not None and m>THR:
                res.append({'page':p,'t0':round(g0,2),'t1':round(g1,2),'sec':round(g1-g0,2),'mean_db':m})
        prev=max(prev,w['end'])
json.dump(res,open('/downloads/state/gapaudit.json','w'),ensure_ascii=False,indent=1)
print('suspicious windows:',len(res),'pages:',len(set(x['page'] for x in res)))
for x in res[:20]: print(x)
