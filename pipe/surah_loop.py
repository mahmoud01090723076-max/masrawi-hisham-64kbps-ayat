"""Daemon: for each surah, wait for page ASR, build, gate, upload. Logs to /downloads/state/progress.jsonl"""
import json, os, re, shutil, subprocess, sys, time
sys.path.insert(0,'/downloads/pipe')
from qdata import Quran
q=Quran()
REPO='/tmp/hrepo'; TOK='/home/sandbox/.vault/github-token-2ddc96/password'
STATE='/downloads/state'
def log(**kw):
    kw['ts']=time.strftime('%H:%M:%S'); print(json.dumps(kw,ensure_ascii=False),flush=True)
    open(STATE+'/progress.jsonl','a').write(json.dumps(kw,ensure_ascii=False)+'\n')
def pages_of(s,slack=1):
    ay=q.ayahs_of_surah(s)
    p0=min(q.pages_of_ayah(ai)[0] for ai in ay); p1=max(q.pages_of_ayah(ai)[1] for ai in ay)
    return list(range(max(1,p0-slack),min(604,p1+slack)+1))
def ready(pages): return all(os.path.exists('/tmp/asr_hisham_%03d.json'%p) for p in pages)
def sh(cmd):
    r=subprocess.run(cmd,shell=True,capture_output=True,text=True)
    return r.returncode,(r.stdout or '')+(r.stderr or '')
def ensure_askpass():
    if not os.path.exists(TOK): return False
    open('/tmp/askpass.sh','w').write('#!/bin/sh\ncase "$1" in *sername*) echo "x-access-token" ;; *) cat %s ;; esac\n'%TOK)
    os.chmod('/tmp/askpass.sh',0o755); return True
def set_status(line):
    p=REPO+'/README.md'; s=open(p).read()
    s=re.sub(r'(## الحالة\n\n).*', lambda m: m.group(1)+line+'\n', s, flags=re.S)
    open(p,'w').write(s)
def push(s,out):
    if not ensure_askpass(): log(s=s,ev='no_token'); return False
    files=sorted(f for f in os.listdir(out) if f.endswith('.mp3') or f.startswith(('manifest-','gates-')))
    for f in files: shutil.copy(os.path.join(out,f),REPO)
    done=sorted(set(int(x[:3]) for x in os.listdir(REPO) if x[:3].isdigit() and x.endswith('.mp3')))
    set_status('العمل جارٍ سورة سورة. المرفوع حتى الآن: %d سورة (%d ملفًا).'%(len(done),len([x for x in os.listdir(REPO) if x.endswith('.mp3')])))
    rc,o=sh('cd %s && git add -- %s README.md && git -c user.name="Instinct QA" -c user.email="qa@instinct.local" commit -q -m "سورة %03d: %d ملفًا"'%(REPO,' '.join(files),s,len([f for f in files if f.endswith('.mp3')])))
    if rc: log(s=s,ev='commit_fail',out=o[-300:]); return False
    rc,o=sh('cd %s && GIT_ASKPASS=/tmp/askpass.sh GIT_TERMINAL_PROMPT=0 git push -q origin HEAD:main'%REPO)
    if rc: log(s=s,ev='push_fail',out=o[-300:]); return False
    rc,o=sh('cd %s && git ls-remote origin main'%REPO)
    log(s=s,ev='pushed',files=len(files),remote=o.split()[0][:8] if o.strip() else '?')
    return True
def upgrade(s,pages,keys=None):
    # upgrade only the pages that hold the failing ayahs, not the whole surah
    if keys:
        import sys as _s
        _s.path.insert(0,'/downloads/pipe')
        from qdata import Quran as _Q
        q=_Q(); need=set()
        for k in keys:
            ai=[a for a in q.ayahs_of_surah(s) if q.ayah_key(a)==k]
            if ai:
                p0,p1=q.pages_of_ayah(ai[0]); need.update(range(p0,p1+1))
        if need: pages=sorted(need)
    m=STATE+'/upgraded-%03d.json'%s
    if os.path.exists(m): return False
    # one whisper model at a time: the box has ~2 GB and two models + build OOMs
    while sh("pgrep -f 'asr_bulk[.]py' > /dev/null")[0] == 0:
        log(s=s,ev='wait_asr_before_upgrade'); time.sleep(60)
    log(s=s,ev='upgrade_small')
    rc,o=sh('cd /downloads && ASR_MODEL=small ASR_BEAM=1 ASR_FORCE=1 ASR_PAGES=%s python3 /downloads/asr_bulk.py'%','.join(map(str,pages)))
    json.dump({'pages':pages,'rc':rc},open(m,'w'))
    return rc==0
for s in range(2,115):
    out='%s/out/%03d'%(STATE,s)
    gpath=out+'/gates-%03d.json'%s
    if os.path.exists(gpath) and json.load(open(gpath)).get('pass'):
        if not os.path.exists('%s/%03d001.mp3' % (REPO, s)):
            push(s, out)      # gate passed but never uploaded
        log(s=s,ev='already_pass'); continue
    pages=pages_of(s)
    while not ready(pages):
        time.sleep(30)
    while sh("pgrep -f 'build2[.]py --surahs' > /dev/null")[0] == 0:
        log(s=s,ev='wait_other_build'); time.sleep(30)
    os.makedirs(out,exist_ok=True)
    sh('python3 /downloads/pipe/ovl.py > /dev/null 2>&1')
    for attempt in (1, 2, 3):
        if attempt == 1 and os.path.exists(gpath):
            sh('rm -f %s/manifest-%03d.jsonl' % (out, s))   # stale partial build
        if attempt > 1:
            sh('rm -f %s/manifest-%03d.jsonl' % (out, s))
        rc, o = sh('cd /downloads && python3 /downloads/pipe/build2.py --surahs %d --out %s --force' % (s, out))
        if rc:
            log(s=s, ev='build_fail', attempt=attempt, out=o[-400:]); break
        rc, o = sh('cd /downloads && python3 /downloads/pipe/gates.py --manifest %s/manifest-%03d.json --out %s --dir %s' % (out, s, gpath, out))
        g = json.load(open(gpath)) if os.path.exists(gpath) else {}
        log(s=s, ev='gate', attempt=attempt, pass_=g.get('pass'), cov=g.get('coverage_pct'),
            miss=len(g.get('missing', [])), flags=len(g.get('sim_flags', [])), span=g.get('span_diff'))
        if g.get('pass'):
            break
        if attempt == 1:
            continue
        if attempt == 2:
            flags = g.get('sim_flags') or []
            hard = (bool(g.get('missing')) or (g.get('coverage_pct') or 0) < 0.85
                    or bool(g.get('bad_levels')) or bool(g.get('bad_size'))
                    or not g.get('span_pass') or len(flags) > 2
                    or any((f.get('self') or 0) < 0.35 for f in flags))
            if not hard:
                break
            bad = [f["key"] for f in (g.get("sim_flags") or [])] + list(g.get("missing") or [])
            if not upgrade(s, pages, bad):
                break
    if os.path.exists(gpath) and json.load(open(gpath)).get('pass'):
        push(s, out)
    else:
        log(s=s, ev='NEEDS_REVIEW')
print('LOOP DONE',flush=True)
