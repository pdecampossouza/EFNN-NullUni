"""Synthetic, deterministic prequential example. Not a paper benchmark."""
import argparse,csv,copy,json
from pathlib import Path
import numpy as np
from efnn_nulluni import EFNNNullUni
from interpretability import rules_text

NAMES=['sensor_A','sensor_B','noise']

def make_stream(n=900,seed=42,drift='gradual',multiclass=False):
    rng=np.random.default_rng(seed); warm=max(30,n//5); lo=int(n*.45); hi=int(n*.65)
    latent=rng.integers(0,2,(n,2)); X=2*latent-1+rng.normal(0,.27,(n,2)); X=np.column_stack([X,rng.normal(0,.8,n)])
    t=np.arange(n)
    if drift=='static': p=np.zeros(n)
    elif drift=='abrupt': p=(t>=n//2).astype(float); lo=hi=n//2
    elif drift=='recurring': p=((t>=n//2)&(t<3*n//4)).astype(float); lo=hi=n//2
    else: p=np.clip((t-lo)/max(1,hi-lo),0,1)
    y=np.where(rng.random(n)<p,latent[:,1],latent[:,0]);
    if multiclass:
        idx=np.flatnonzero((t>=hi)&(rng.random(n)<.27)); X[idx,:2]=rng.normal(2.6,.25,(len(idx),2)); y[idx]=2
    return X,y,warm,(lo,hi) if drift!='static' else None

def run(n=900,seed=42,drift='gradual',gamma=3.,forgetting=.99,multiclass=False,weighted=True,connector='alternating'):
    if n<100: raise ValueError('n must be >=100')
    X,y,warm,region=make_stream(n,seed,drift,multiclass); model=EFNNNullUni(gamma,forgetting,weighted,connector).fit(X[:warm],y[:warm]); frozen=copy.deepcopy(model)
    snapshots=[model.snapshot()]; trace=[]; explanations={}; picks={warm, n//2, n-1}; seen=[]; seen_f=[]
    for t in range(warm,n):
        x,k=X[t],y[t]; ex=model.explain_one(x); pred=ex['prediction']; f=frozen.predict_one(x); seen.append(pred==k); seen_f.append(f==k)
        if t in picks: explanations[t]={'true':int(k),'explanation':ex,'x':x.copy()}
        model.learn_one(x,k)
        trace.append({'t':t,'true':int(k),'pred':int(pred),'frozen_pred':int(f),'accuracy':float(np.mean(seen)),'frozen_accuracy':float(np.mean(seen_f)),'rolling_accuracy':float(np.mean(seen[-75:])),'rules':len(model.soda.ids),'planes':len(model.soda.planes),'classes':len(model.classes),'max_rule_change':max(model.changes.values(),default=0.),**{name:float(v) for name,v in zip(NAMES,model.relevance.w)}})
        if t%10==0 or t in picks: snapshots.append(model.snapshot())
    summary={'seed':seed,'n':n,'bootstrap':warm,'drift':drift,'gamma':gamma,'forgetting':forgetting,'weighted_soda':weighted,'connector':connector,'multiclass':multiclass,'accuracy':trace[-1]['accuracy'],'frozen_accuracy':trace[-1]['frozen_accuracy'],'last_75_accuracy':trace[-1]['rolling_accuracy'],'initial_rules':len(snapshots[0]['rules']),'final_rules':trace[-1]['rules'],'final_classes':trace[-1]['classes'],'events':len(model.events)}
    return dict(X=X,y=y,trace=trace,snapshots=snapshots,explanations=explanations,summary=summary,events=model.events,model=model,region=region)

def save(result,out):
    from plots import make_plots
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    with (out/'history.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(result['trace'][0])); wr.writeheader(); wr.writerows(result['trace'])
    with (out/'events.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['t','event','id']); w.writerows(result['events'])
    (out/'summary.json').write_text(json.dumps(result['summary'],indent=2)+'\n')
    snap=result['snapshots'][-1]; (out/'rules_full.txt').write_text(rules_text(snap,NAMES,0)+'\n'); (out/'rules_compact.txt').write_text(rules_text(snap,NAMES,.8)+'\n')
    make_plots(result,out)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--n',type=int,default=900); p.add_argument('--seed',type=int,default=42); p.add_argument('--drift',choices=['static','abrupt','gradual','recurring'],default='gradual'); p.add_argument('--gamma',type=float,default=3); p.add_argument('--forgetting',type=float,default=.99); p.add_argument('--connector',choices=['alternating','AND','OR'],default='alternating'); p.add_argument('--unweighted',action='store_true'); p.add_argument('--multiclass',action='store_true'); p.add_argument('--out',default='example_output/binary'); a=p.parse_args(); r=run(a.n,a.seed,a.drift,a.gamma,a.forgetting,a.multiclass,not a.unweighted,a.connector); save(r,a.out); print(json.dumps(r['summary'],indent=2))
