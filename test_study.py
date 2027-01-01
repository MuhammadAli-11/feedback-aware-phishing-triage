"""Small, independent enumeration and input-integrity checks. No network."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import itertools as it
import unittest
import numpy as np
import core,moment,replay,scores,streams


class Study(unittest.TestCase):
    def test_exact(self):
        self.assertEqual(moment.first_failure(moment.SMALL),4)
        self.assertEqual(moment.first_failure(moment.PILOT),2)
        for k in range(4):
            d,w,loss = moment.solve(moment.SMALL,k,k)
            if k<3:
                self.assertAlmostEqual(d["adaptive"],1)
            else:
                np.testing.assert_allclose(loss,[43/44,35/176,43/44],atol=1e-8)
                np.testing.assert_allclose(w*5,[0,0,140/33,0],atol=1e-8)
        for m in (0,1,2):
            self.assertAlmostEqual(moment.solve(moment.SMALL,3,m,.02,.15)[0]["adaptive"],1)
        self.assertEqual(moment.predict(moment.PILOT,53,1,0,0),"strict")
        self.assertEqual(moment.predict(moment.PILOT,54,1,0,0),"boundary_or_outside")

    def test_brute(self):
        # Enumerate ordered draws, independent report flips, and tied review slots.
        n = np.array([5,3,4,3])
        y = np.array([2,1,3,0])
        mu = np.array([.5,.35,.5,.1])
        for k,m in [(3,2),(3,0),(3,3),(5,3)]:
            for fp,fn in [(0.,0.),(.2,.05),(.7,.4)]:
                result = core.analyze(n,y,mu,8,k,m,fp,fn,2.)
                estimates = []
                for order in it.permutations(range(5),k):
                    true = np.array(order)<2
                    values = np.where(true[:m],1-fn,fp)
                    reward = 0.
                    for reported in it.product([0,1],repeat=m):
                        prob = np.prod(np.where(reported,values,1-values))
                        score = mu.copy()
                        score[0] = (1+sum(reported))/(2+m)
                        left = n.copy()
                        left[0] -= k
                        rem = y.copy()
                        rem[0] -= true.sum()
                        labels = np.repeat(rem/np.maximum(1,left),left)
                        marks = np.repeat(score,left)
                        cut = sorted(marks,reverse=True)[7-k]
                        reward += prob*(true.sum()+labels[marks>cut].sum()+
                                        (8-k-(marks>cut).sum())*labels[marks==cut].mean())
                    estimates.append(reward)
                self.assertAlmostEqual(np.mean(estimates),result["updated"],places=10)

    def test_selector_boundary(self):
        n = np.array([25,10,4,3])
        mu = np.array([.8,.5,.1,.1])
        for y in (np.array([22,4,3,0]),np.array([2,10,0,0])):
            r = core.analyze(n,y,mu,20,10,0)
            self.assertAlmostEqual(r["vs_blind"],0)
            self.assertAlmostEqual(r["forced"],0)
        streams._self_check()

    def test_csv(self):
        with TemporaryDirectory() as d:
            p = Path(d)/"numeric.csv"
            heading = ["part","item_id","group_id","y","score_a","score_b"]
            data = [["cal" if i<30 else "test",str(i),str(i),i%2,(i%7)/7,(i%13)/13] for i in range(60)]
            def save(rows):
                with p.open("w",newline="") as fp:
                    csv.writer(fp).writerows([heading,*rows])
            save(data)
            scores.run(Path(d),False,1,p)
            for idx,value in [(2,"0"),(1,"1"),(5,"nan"),(4,1.2),(3,"2")]:
                last = data[-1].copy()
                last[idx] = value
                save(data[:-1]+[last])
                with self.assertRaises(ValueError):
                    scores.fresh(p)

    def test_frozen_data(self):
        if not (replay.DATA/"counts.npz").exists():
            self.skipTest("Optional replay inputs absent")
        replay.corpus()
        if (replay.DATA/"scores.npz").exists():
            self.assertEqual(len(list(scores.cohorts())),14)


if __name__=="__main__":
    unittest.main()
