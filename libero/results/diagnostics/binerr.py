import json, sys
import numpy as np
def bins(t):
    t=(t or '').strip()
    try: return [int(x) for x in t.split(' ')]
    except Exception: return None
for p in sys.argv[1:]:
    d=json.load(open(p))
    errs=[]; errs_all=[]; nvalid=0; ntot=0
    for t in sorted(d, key=int):
        gt=np.array(bins(d[t]['gt']))
        comp=[b[:56] for b in (bins(s) for s in d[t]['samples']) if b is not None and len(b)>=56]
        ntot+=len(d[t]['samples']); nvalid+=len(comp)
        if not comp: continue
        arr=np.sort(np.stack([np.array(c).reshape(8,7) for c in comp]),axis=0)
        med=arr[(len(comp)-1)//2].reshape(-1)
        g=gt.reshape(8,7); m=med.reshape(8,7)
        errs.append(np.abs(m[:4,:6]-g[:4,:6]).mean())
        errs_all.append(np.abs(m-g).mean())
    print(p, 'frames', len(d), 'valid', nvalid, '/', ntot, 'mean|bin err| first4 motion dims %.1f' % np.mean(errs), 'all8x7 %.1f' % np.mean(errs_all), 'per-frame', [round(float(e),1) for e in errs])
