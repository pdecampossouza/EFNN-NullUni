"""Educational Python port/reconstruction of EFNN-NullUni (2022)."""
import numpy as np
from weighted_soda import WeightedSODA
from feature_relevance import IncrementalLOFO
from operators import null_unineuron
from learning import RWLS
from interpretability import rule_change,rules_text

class EFNNNullUni:
    def __init__(self,gamma=3.,forgetting=1.,weighted=True,connector='alternating',sigma_floor=.08,omega=1000.):
        if connector not in ('alternating','AND','OR'): raise ValueError('invalid connector')
        self.soda=WeightedSODA(gamma,weighted,sigma_floor); self.rwls=RWLS(forgetting,omega); self.connector=connector
    def _mode(self,i): return ('AND' if i%2 else 'OR') if self.connector=='alternating' else self.connector
    def _z(self,x):
        X=np.atleast_2d(np.asarray(x,float)); a=np.exp(-.5*((X[:,None,:]-self.soda.centers)/self.soda.sigmas)**2)
        z=np.empty(a.shape[:2]); w=self.relevance.w
        for k,rid in enumerate(self.soda.ids):
            e,u=(0,1) if self._mode(rid)=='AND' else (0,0)
            z[:,k]=null_unineuron(a[:,k,:],w,e,u)
        return np.column_stack((np.ones(len(X)),z))
    def fit(self,X,y):
        X=np.asarray(X,float); y=np.asarray(y)
        if X.ndim!=2 or len(X)!=len(y) or len(X)<2 or not np.isfinite(X).all(): raise ValueError('invalid bootstrap')
        self.classes=list(np.unique(y)); self.relevance=IncrementalLOFO(X.shape[1]); self.events=[]; self.t=len(X)
        for x,k in zip(X,y): self.relevance.update(x,k,recompute=False)
        self.relevance.calculate(); self.soda.fit(X,self.relevance.w)
        Y=np.array([[float(k==c) for c in self.classes] for k in y]); self.rwls.fit(self._z(X),Y,self.soda.ids)
        return self
    def scores(self,x): return (self._z(x)@self.rwls.V)[0]
    def predict_one(self,x): return self.classes[int(np.argmax(self.scores(x)))]
    def explain_one(self,x):
        z=self._z(x)[0]; contributions=z[1:,None]*self.rwls.V[1:]; scores=self.rwls.V[0]+contributions.sum(axis=0)
        return {'ids':list(self.soda.ids),'classes':list(self.classes),'scores':scores,'bias':self.rwls.V[0].copy(),'activations':z[1:],'contributions':contributions,'prediction':self.classes[int(np.argmax(scores))]}
    def snapshot(self):
        return {'t':self.t,'classes':list(self.classes),'weights':self.relevance.w.copy(),'rules':[{'id':i,'center':c.copy(),'sigma':s.copy(),'support':int(n),'connector':self._mode(i),'coefficients':v.copy()} for i,c,s,n,v in zip(self.soda.ids,self.soda.centers,self.soda.sigmas,self.soda.support,self.rwls.V[1:])]}
    def show_rules(self,names=None,min_relevance=.8): return rules_text(self.snapshot(),names,min_relevance)
    def learn_one(self,x,y):
        x=np.asarray(x,float)
        if x.shape!=self.relevance.w.shape or not np.isfinite(x).all(): raise ValueError('invalid observation')
        old={r['id']:r for r in self.snapshot()['rules']}; self.t+=1
        # Algorithm 1: premises with previous weights, then observed-label LOFO.
        self.soda.update(x,self.relevance.w); self.relevance.update(x,y)
        if y not in self.classes: self.classes.append(y); self.events.append((self.t,'class_birth',str(y)))
        new=set(self.soda.ids)
        for i in sorted(new-old.keys()): self.events.append((self.t,'rule_birth',i))
        for i in sorted(old.keys()-new): self.events.append((self.t,'rule_retire',i))
        self.rwls.resize(self.soda.ids,len(self.classes))
        z=self._z(x)[0]; target=np.array([float(y==c) for c in self.classes]); self.rwls.update(z,target)
        self.changes={i:rule_change(old[i]['center'],old[i]['sigma'],c,s) for i,c,s in zip(self.soda.ids,self.soda.centers,self.soda.sigmas) if i in old}
        return self
