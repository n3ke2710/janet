import unittest
import numpy as np
from janet import quantile, rank, standardize, kth, calibrate, intervals
from experiment import ar_data, real_data, days, evaluate, measure, predict, simulate, windows

class Tests(unittest.TestCase):
    def test_exact_rank(self):
        self.assertEqual(rank(479,.1),432)
        self.assertEqual(rank(119,.1),108)
        self.assertTrue(np.isinf(quantile(np.arange(8),.1)))
        self.assertEqual(quantile(np.arange(9),.1),8)
        self.assertEqual(quantile(np.arange(99),.7),29)
        for a in [0,1,-1]:
            with self.assertRaises(ValueError): rank(7,a)

    def test_by_hand(self):
        z=np.array([[.2,1.3,2.1,.5],[1.,1.,.5,.5]])
        np.testing.assert_equal(kth(z,2),[1.3,1])
        for k in (0,5):
            with self.assertRaises(ValueError): kth(z,k)
        with self.assertRaises(ValueError): standardize(z,z,0)

    def test_event_including_ties(self):
        z=np.random.default_rng(974).integers(0,7,(500,12))
        for k in range(1,13):
            np.testing.assert_array_equal(kth(z,k),np.sort(z,axis=1)[:,-k])
            for q in range(7):
                np.testing.assert_array_equal(kth(z,k)<=q, (z>q).sum(1)<k)

    def test_finite_sample_by_enumeration(self):
        # Each of the 20 trajectories serves once as the new observation.
        z=np.random.default_rng(20).uniform(size=(20,6))
        for k in (1,2,3):
            success=0
            for i in range(len(z)):
                train=np.delete(z,i,axis=0)
                q=calibrate(train,np.zeros_like(train),1,k,.1)
                success+=int((z[i]>q).sum()<k)
            self.assertEqual(success,18)

    def test_full_and_simple_versions(self):
        for d in [ar_data(0,False),ar_data(0,True),real_data(days(),0)[0]]:
            y,p,s,n=d
            for method,h,a,k,c,j,t,w in evaluate(d,(6,),(.1,)):
                if method not in s: continue
                q=calibrate(y[:n,:h],p[:n,:h],s[method][:n,:h],k,a)
                lo,hi=intervals(p[n:,:h],s[method][n:,:h],q)
                cnt=((y[n:,:h]>hi)|(y[n:,:h]<lo)).sum(1)
                self.assertAlmostEqual(c,(cnt<k).mean())
                self.assertAlmostEqual(j,(cnt==0).mean())
                self.assertAlmostEqual(t,1-cnt.mean()/h)
                self.assertAlmostEqual(w,np.prod(hi-lo,axis=1).__pow__(1/h).mean(),places=6)

    def test_rotations(self):
        cal=np.arange(479)
        win=windows(np.r_[cal,cal[:29]],30)
        for i in range(len(cal)):
            np.testing.assert_equal(win[i],np.roll(cal,-i)[:30])

    def test_no_test_label_leakage(self):
        x=days()
        (y,f,s,n),ids=real_data(x,0)
        x[ids,12:]+=100000.
        (other,g,t,m),_=real_data(x,0)
        np.testing.assert_equal(y[:n],other[:m])
        np.testing.assert_equal(f,g)
        for key in s: np.testing.assert_equal(s[key],t[key])
        self.assertFalse(np.array_equal(y[n:],other[m:]))

if __name__=='__main__': unittest.main()
