"""Wait for Kaggle notebook runs to finish, then download and unzip their outputs. Run it on YOUR computer.

Usage:  python wait_and_download.py YOUR_USERNAME/notebook-slug [YOUR_USERNAME/another-slug ...]
The slug is the last part of the notebook URL: kaggle.com/code/YOUR_USERNAME/<slug>
Needs: pip install kaggle   and a Kaggle API token set up (see the instructions in the chat).
"""
import os, subprocess, sys, time, zipfile
from datetime import datetime

CHECK_EVERY_MIN, MAX_HOURS = 5, 12
DEST = os.path.join(os.path.expanduser('~'), 'kaggle_results')

def log(msg): print(f'{datetime.now():%Y-%m-%d %H:%M}  {msg}', flush=True)

def status(kernel):
    r = subprocess.run(['kaggle', 'kernels', 'status', kernel], capture_output=True, text=True)
    text = (r.stdout + r.stderr).lower()
    for s in ('complete', 'error', 'cancel', 'running', 'queued'):
        if s in text: return s
    return 'unknown: ' + text.strip()[:200]

def download(kernel):
    out = os.path.join(DEST, kernel.replace('/', '__')); os.makedirs(out, exist_ok=True)
    r = subprocess.run(['kaggle', 'kernels', 'output', kernel, '-p', out, '-o'], capture_output=True, text=True)
    log(f'{kernel}: download finished ({(r.stdout + r.stderr).strip()[-200:]})')
    for root, _, files in os.walk(out):
        for f in files:
            if f.endswith('.zip'):
                z = os.path.join(root, f); zipfile.ZipFile(z).extractall(os.path.join(out, f[:-4])); log(f'unzipped {f}')
    log(f'saved to {out}')

if __name__ == '__main__':
    kernels = sys.argv[1:]
    if not kernels: sys.exit(__doc__)
    pending, start = set(kernels), time.time()
    log(f'watching {len(pending)} notebook(s); results will go to {DEST}')
    while pending and time.time() - start < MAX_HOURS * 3600:
        for k in sorted(pending):
            s = status(k); log(f'{k}: {s}')
            if s == 'complete': download(k); pending.discard(k)
            elif s in ('error', 'cancel'): log(f'{k}: run failed or was cancelled; downloading whatever it saved'); download(k); pending.discard(k)
            elif s.startswith('unknown'): log('could not read the status; check that the kaggle command works and the slug is right')
        if pending: time.sleep(CHECK_EVERY_MIN * 60)
    log('done' if not pending else f'stopped after {MAX_HOURS} h; still pending: {", ".join(pending)}')
