"""Gaussian intersection similarity (Eqs.65--68), not Bhattacharyya distance."""
import numpy as np

def gaussian_overlap(c1,s1,c2,s2):
    # The crossing between centers has highest common membership. Equal centers
    # intersect at their common peak. Avoid ill-conditioned quadratic roots.
    return np.exp(-.5*((np.asarray(c1)-c2)/(np.asarray(s1)+s2))**2)

def rule_change(c1,s1,c2,s2):
    return float(1-np.min(gaussian_overlap(c1,s1,c2,s2)))

def rules_text(snapshot,names=None,min_relevance=.8):
    w=snapshot['weights']; names=names or [f'x{i+1}' for i in range(len(w))]; out=[]
    for r in snapshot['rules']:
        terms=[f'{name} is Gaussian(c={c:.3f}, sigma={s:.3f}) [impact={v:.3f}]' for name,c,s,v in zip(names,r['center'],r['sigma'],w) if v>=min_relevance]
        link=' '+r['connector']+' '
        scores=', '.join(f'{k}: {v:.4f}' for k,v in zip(snapshot['classes'],r['coefficients']))
        out.append(f"R{r['id']:03d}: IF "+(link.join(terms) or '[all terms hidden]')+f' THEN coefficients {{{scores}}}; support={r["support"]}')
    return '\n'.join(out)
