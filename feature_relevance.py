"""Incremental LOFO, full class covariance, Eqs. 22--25."""
import numpy as np

class IncrementalLOFO:
    def __init__(self, d, ridge=1e-8):
        self.d, self.ridge = d, ridge
        self.stats = {}
        self.w = np.ones(d)
        self.J = np.zeros(d)

    def update(self, x, y, recompute=True):
        x = np.asarray(x,float)
        n, m, M2 = self.stats.get(y,(0,np.zeros(self.d),np.zeros((self.d,self.d))))
        delta = x-m
        m = m+delta/(n+1)
        self.stats[y]=(n+1,m,M2+np.outer(delta,x-m))
        if recompute: self.calculate()
        return self.w.copy()

    def calculate(self):
        if len(self.stats)<2 or self.d==1:
            self.w=np.ones(self.d); return self.w
        N=sum(n for n,_,_ in self.stats.values())
        mean=sum(n*m for n,m,_ in self.stats.values())/N
        Sw=sum(M2/max(n-1,1) for n,_,M2 in self.stats.values())
        Sb=sum(n*np.outer(m-mean,m-mean) for n,m,_ in self.stats.values())
        for j in range(self.d):
            keep=np.arange(self.d)!=j
            A=Sw[np.ix_(keep,keep)]; B=Sb[np.ix_(keep,keep)]
            reg=self.ridge*max(1.,np.trace(A)/len(A))
            self.J[j]=max(0.,float(np.trace(np.linalg.solve(A+reg*np.eye(len(A)),B))))
        mx=self.J.max()
        self.w=np.clip(1-(self.J-self.J.min())/mx,0,1) if mx>1e-12 else np.ones(self.d)
        return self.w
