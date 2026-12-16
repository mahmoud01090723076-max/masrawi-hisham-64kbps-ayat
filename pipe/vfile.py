"""Isolated transcription check for individual ayah files (the final judge).
Usage: python3 vfile.py --manifest M --keys key1,key2,... [--limit N] [--model small] [--out J]
For each key: transcribe the file alone, fuzzy-match (>=0.7) its words against the
ayah text, recall = matched expected words / expected words.
Flag rule: recall < 0.6 or recall < page-median - 0.3.
"""
import argparse, json, os, sys, difflib
sys.path.insert(0,'/downloads/pipe')
from qdata import Quran, norm_ar
from faster_whisper import WhisperModel

def toks(s):
    return [n for n in (norm_ar(t) for t in s.split()) if n]

def recall(exp, got):
    if not exp: return 1.0
    hit = 0; j = 0
    for e in exp:
        best = 0.0; bi = -1
        for k in range(j, min(len(got), j+6)):
            r = difflib.SequenceMatcher(None, e, got[k]).ratio()
            if r > best: best, bi = r, k
        if best >= 0.7:
            hit += 1; j = bi + 1
    return hit / len(exp)

ap = argparse.ArgumentParser()
ap.add_argument('--manifest', required=True)
ap.add_argument('--keys', default='')
ap.add_argument('--first-of-page', action='store_true')
ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--model', default='base')
ap.add_argument('--out', default='')
a = ap.parse_args()
q = Quran()
man = json.load(open(a.manifest))
files = {f['key']: f for f in man['files']}
outdir = os.path.dirname(a.manifest)
if a.first_of_page:
    keys = []
    seen = set()
    for f in man['files']:
        if f['kind'] != 'ayah': continue
        pg = None
        for p, sp in man['page_spans'].items():
            if sp[0] <= f['start'] < sp[1]: pg = p; break
        if pg and pg not in seen:
            seen.add(pg); keys.append(f['key'])
else:
    keys = [k for k in a.keys.split(',') if k]
if a.limit: keys = keys[:a.limit]
m = WhisperModel(a.model, device='cpu', compute_type='int8', cpu_threads=1, download_root='/tmp/models')
res = []
for k in keys:
    f = files.get(k)
    if not f: continue
    path = os.path.join(outdir, k + '.mp3')
    if not os.path.exists(path): continue
    segs, info = m.transcribe(path, language='ar', word_timestamps=False, beam_size=1,
                              vad_filter=False, condition_on_previous_text=False)
    got = toks(' '.join(s.text for s in segs))
    exp = toks(f.get('expected_align') or f.get('expected') or '')
    r = recall(exp, got)
    if f.get('muqattaa'):
        # muqatta'at: whisper merges the letter names into one token ("الفلام من")
        r = max(r, difflib.SequenceMatcher(None, ''.join(exp), ''.join(got)).ratio())
    res.append({'key': k, 'recall': round(r, 3), 'n_exp': len(exp), 'n_got': len(got),
                'exp': ' '.join(exp)[:90], 'got': ' '.join(got)[:90]})
    print('%-8s recall=%.2f exp=%d got=%d | %s' % (k, r, len(exp), len(got), ' '.join(got)[:60]), flush=True)
if a.out: json.dump(res, open(a.out, 'w'), ensure_ascii=False, indent=1)
print('DONE', len(res), flush=True)
