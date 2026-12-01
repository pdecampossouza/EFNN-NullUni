"""Indicator-based recursive weighted least squares (Eqs. 61--64)."""
import numpy as np

class RWLS:
    def __init__(self,forgetting=1.,omega=1000.):
        if not 0<forgetting<=1 or omega<=0: raise ValueError('invalid RWLS parameters')
        self.psi,self.omega=forgetting,omega
    def fit(self,Z,Y,ids):
        self.ids=list(ids); self.V=np.linalg.pinv(Z,rcond=1e-8)@Y; self.Q=np.eye(Z.shape[1])*self.omega
    def resize(self,ids,nclasses):
        # Bias is first; preserve submatrix for surviving rule identities.
        old=[0]+self.ids; new=[0]+list(ids); pairs=[(i,old.index(k)) for i,k in enumerate(new) if k in old]
        ii,jj=map(list,zip(*pairs)); V=np.zeros((len(new),nclasses)); Q=np.eye(len(new))*self.omega
        V[np.ix_(ii,range(self.V.shape[1]))]=self.V[jj]; Q[np.ix_(ii,ii)]=self.Q[np.ix_(jj,jj)]
        self.ids=list(ids); self.V=V; self.Q=Q
    def update(self,z,y):
        qz=self.Q@z; gain=qz/(self.psi+z@qz)
        self.V+=np.outer(gain,y-z@self.V)
        self.Q=(self.Q-np.outer(gain,qz))/self.psi; self.Q=(self.Q+self.Q.T)/2
