"""Offline replay of the two fitted linear filters. Original weights are read-only."""
from pathlib import Path
import argparse, csv, hashlib, platform
import numpy as np

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT/'权重' if (ROOT/'权重').is_dir() else ROOT.parent/'程序'

def rows(name):
    with (ROOT/name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def require(ok, message):
    if not ok:
        raise ValueError(message)

def features(gray, ratio):
    # Same operations as viewmodel.py after crop, resize and conversion to grayscale.
    dy, dx = np.gradient(np.asarray(gray, dtype=float))
    angle = (np.arctan2(dy, dx)*8/np.pi).astype(int) % 8
    mag = np.hypot(dx, dy)
    hist = np.stack([(mag*(angle == i)).reshape(4,16,2,16).sum((1,3))
                     for i in range(8)], -1)
    return np.r_[(hist/(np.linalg.norm(hist,axis=-1,keepdims=True)+1)).flatten(), ratio, 1.]

def from_originals(records, path):
    from PIL import Image
    from viewmodel import features as extract
    for row in rows('样图索引.csv'):
        p = path/row['AI生成文件']
        require(hashlib.sha256(p.read_bytes()).hexdigest()==row['SHA256'], str(p))
    previous = None
    result = []
    for row in records:
        if previous != row['file']:
            previous = row['file']
            im = Image.open(path/previous).convert('RGB')
        result.append(extract(im,[float(row[k]) for k in ['l','t','r','b']]))
    return np.array(result)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--images', type=Path, help='Optional folder with all 35 original AI images')
    args = parser.parse_args()
    out = ROOT/'复现输出'
    out.mkdir(exist_ok=True)
    log = []
    def report(line):
        log.append(line)
        print(line, flush=True)
    report('Python '+platform.python_version()+' / NumPy '+np.__version__)
    for line in rows('权重清单.csv'):
        p = WEIGHTS/line['文件']
        require(hashlib.sha256(p.read_bytes()).hexdigest()==line['SHA256'], p.name+' hash mismatch')
        report('SHA-256 OK  '+p.name)
    rec = rows('候选与标签.csv')
    with np.load(ROOT/'训练切片.npz',allow_pickle=False) as z:
        gray = z['gray']
    require(gray.shape==(279,64,32) and len(rec)==279, 'Bad patch count')
    require(all(int(r['id'])==i for i,r in enumerate(rec)), 'Candidate order mismatch')
    X = np.array([features(a,float(b['ratio'])) for a,b in zip(gray,rec)])
    if args.images:
        require(np.array_equal(X,from_originals(rec,args.images)), 'Features differ from originals')
        report('All 279 vectors match the original images.')
    parts = np.array([r['split'] for r in rec])
    y = np.array([int(r['label'] or -1) for r in rec])
    score = np.array([float(r['score'] or 0) for r in rec])
    ws = []
    for name,group,n in [('view.npy',['train'],91),('pole25.npy',['train','extra'],124)]:
        mask = np.isin(parts,group)
        A, b = X[mask], y[mask]
        require(A.shape==(n,66) and (b==1).sum()==43 and (b==0).sum()==n-43, 'Check labels')
        W = np.linalg.solve(A.T@A + 1.5*np.eye(66), A.T@b)
        ref = np.load(WEIGHTS/name,allow_pickle=False)
        err = np.max(np.abs(W-ref))
        np.save(out/name,W,allow_pickle=False)
        exact = (out/name).read_bytes()==(WEIGHTS/name).read_bytes()
        report(f'{name}  n={n}, pos=43, neg={n-43}, max_abs_diff={err:.6g}, file_identical={exact}')
        require(np.isfinite(err) and err<1e-10, 'Weights outside numerical tolerance')
        ws.append(W)
    # Check only candidate labels. There are no image-level ground truth counts here.
    check = parts=='check'
    require(check.sum()==134 and (y[check]==1).sum()==90, 'Check holdout')
    v,p = (X@w for w in ws)
    report('Holdout candidates only. Shadow rules and detector misses excluded.')
    report('threshold   stage        TP  FP  FN  TN   precision   recall')
    for limit in [.30,.12]:
        base = score>=limit
        first = base & ((score>=.75) | (v>=.4))
        both = first & ((score>=.65) | (p>=.25))
        for label,m in [('score',base),('view',first),('view+pole',both)]:
            tp,fp,fn,tn = [int(np.sum(check & (m==pred) & (y==truth)))
                            for pred,truth in [(1,1),(1,0),(0,1),(0,0)]]
            report(f'{limit:.2f}        {label:10}  {tp:2}  {fp:2}  {fn:2}  {tn:2}    {tp/(tp+fp):.2%}    {tp/(tp+fn):.2%}')
    with (out/'逐框复核.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['id','label','score','view','pole25','通过两级复核_12%'])
        for i in np.flatnonzero(check):
            writer.writerow([i,y[i],score[i],v[i],p[i],int(both[i])])
    report('PASS')
    (out/'report.txt').write_text('\n'.join(log)+'\n','utf8')

if __name__=='__main__':
    main()
