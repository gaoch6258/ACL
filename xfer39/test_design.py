from design import plan,advantage,compare
import unittest,statistics

class Tests(unittest.TestCase):
    def test_matched(self):
        for seed in (3901,3902,3903):
            for i in range(48):
                t=plan(seed,i)
                self.assertEqual(t,plan(seed,i))
                for d,s,r in t:
                    self.assertNotEqual(s,r)
                    self.assertEqual(s//4,r//4)
                    self.assertEqual(d//4,(s//4+1)%3)
    def test_advantage(self):
        for i in range(9):
            v=[1]*i+[0]*(8-i)
            self.assertEqual(len(advantage(v)),8)
            for h,t in zip(v,advantage(v)):
                self.assertAlmostEqual((h-i/8)/(statistics.stdev(v)+1e-4),t)
    def test_comparison(self):
        a=dict(n=576,total=800,correct=451,q16=0,start='c',matched='d',tests='c')
        b=dict(a,correct=461,q16=4608)
        z=compare(dict(self=a,q4=b))['q4']
        self.assertEqual(z['delta_acc_pp'],1.25)
        self.assertEqual(z['delta_q'],.5)
        with self.assertRaises(AssertionError):compare(dict(self=a,q4=dict(b,start='other')))
if __name__=='__main__':unittest.main()
