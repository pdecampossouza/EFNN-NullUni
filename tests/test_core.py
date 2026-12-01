import unittest
import numpy as np
from operators import null_uninorm,transform,null_unineuron
from feature_relevance import IncrementalLOFO
from weighted_soda import WeightedSODA,distances
from learning import RWLS
from interpretability import gaussian_overlap,rule_change
from demo import make_stream,run
from efnn_nulluni import EFNNNullUni

class TestCore(unittest.TestCase):
    def test_operator(self):
        x=np.linspace(0,1,11); a,b=np.meshgrid(x,x)
        for e,u in ((0,0),(0,1),(1,1),(.8,.3)):
            z=null_uninorm(a,b,e,u); np.testing.assert_allclose(z,null_uninorm(b,a,e,u)); self.assertTrue(np.all((z>=0)&(z<=1)))
        np.testing.assert_allclose(null_uninorm(a,b,0,1),np.minimum(a,b))
        np.testing.assert_allclose(null_uninorm(a,b,0,0),np.maximum(a,b))
    def test_transform(self):
        a=np.linspace(0,1,11)
        for beta in (0,.5,1):
            np.testing.assert_allclose(transform(a,1,beta),a); np.testing.assert_allclose(transform(a,0,beta),beta)
        self.assertAlmostEqual(float(null_unineuron([.2,.9],[1,0],0,1)),.2)
        self.assertAlmostEqual(float(null_unineuron([.2,.9],[1,0],0,0)),.2)
    def test_lofo(self):
        X,y,_,_=make_stream(120,drift='static'); f=IncrementalLOFO(3)
        for x,k in zip(X,y): f.update(x,k,recompute=False)
        f.calculate(); self.assertEqual(f.w.argmax(),0)
        for k,(n,m,M2) in f.stats.items():
            np.testing.assert_allclose(m,X[y==k].mean(0)); np.testing.assert_allclose(M2/(n-1),np.cov(X[y==k].T))
    def test_weighted_distances(self):
        m,a=distances([1,0],[1,9],np.array([1.,0.])); self.assertAlmostEqual(m.item(),0); self.assertAlmostEqual(a.item(),0)
        m,a=distances([0,0],[0,0],np.ones(2)); self.assertAlmostEqual(a.item(),0)
    def test_soda_support(self):
        X,y,_,_=make_stream(100); s=WeightedSODA(4).fit(X[:30],np.ones(3))
        for x in X[30:]: s.update(x,np.ones(3))
        self.assertEqual(sum(p.n for p in s.planes),len(X)); self.assertEqual(s.support.sum(),len(X)); self.assertTrue(np.all(s.sigmas>0))
    def test_rwls(self):
        Z=np.array([[1,.2],[1,.8]]); Y=np.eye(2); r=RWLS(); r.fit(Z,Y,[4]); v,q=r.V.copy(),r.Q.copy(); r.resize([4,8],3); np.testing.assert_allclose(r.V[:2,:2],v); np.testing.assert_allclose(r.Q[:2,:2],q); z=np.array([1,.3,.2]); y=np.array([0,0,1]); old=r.V.copy(); gain=r.Q@z/(1+z@r.Q@z); r.update(z,y); np.testing.assert_allclose(r.V,old+np.outer(gain,y-z@old)); self.assertTrue(np.linalg.eigvalsh(r.Q).min()>0)
    def test_rule_change(self):
        self.assertAlmostEqual(gaussian_overlap(0,1,2,1),np.exp(-.5)); self.assertEqual(rule_change(np.array([1]),np.array([.5]),np.array([1]),np.array([1.])),0)
    def test_explanation_and_prediction_purity(self):
        X,y,w,_=make_stream(120); m=EFNNNullUni().fit(X[:w],y[:w]); V=m.rwls.V.copy(); e=m.explain_one(X[w]); np.testing.assert_allclose(e['bias']+e['contributions'].sum(0),m.scores(X[w])); np.testing.assert_allclose(V,m.rwls.V); self.assertEqual(e['prediction'],m.predict_one(X[w]))
    def test_new_class(self):
        X,y,w,_=make_stream(120); m=EFNNNullUni().fit(X[:w],y[:w]); self.assertNotIn(2,m.classes); m.learn_one(np.array([4.,4.,0.]),2); self.assertIn(2,m.classes); self.assertEqual(m.rwls.V.shape,(len(m.soda.ids)+1,3)); self.assertTrue(np.isfinite(m.rwls.V).all())
    def test_determinism(self):
        a=run(n=120); b=run(n=120); self.assertEqual(a['trace'],b['trace']); self.assertEqual(a['events'],b['events'])
    def test_snapshot_copy(self):
        X,y,w,_=make_stream(120); m=EFNNNullUni().fit(X[:w],y[:w]); s=m.snapshot(); a=s['weights'].copy(); m.learn_one(X[w],y[w]); np.testing.assert_allclose(s['weights'],a)

if __name__=='__main__': unittest.main()
