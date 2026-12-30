"""Independent arithmetic checks. Run with python -m unittest -v."""
import unittest
import proposal as m
import numpy as np

class TestMSVD(unittest.TestCase):
    def test_source_spectra(self):
        m.initialize()
        a=m.DATA
        s=np.linalg.svd(a['Iris'],compute_uv=False)
        np.testing.assert_allclose(s,[25.0899,6.0079,3.4205,1.8785],atol=.00005)
        s=np.linalg.svd(a['Digits'],compute_uv=False)
        self.assertAlmostEqual((s[1]/s[0])**2,.91458887537,places=9)
        with np.load(m.ROOT/'proposal.npz') as f:
            s=np.linalg.svd(f['Digits'].astype(float),compute_uv=False)
        self.assertAlmostEqual((s[1]/s[0])**2,.06684003,places=7)

    def test_exact_integer_products(self):
        rng=np.random.default_rng(123)
        for r in (1,4):
            a=rng.integers(-127,128,(7,12))
            y=rng.integers(-255,256,(12,3))
            g=m.read(m.program(a,1,rng,reps=r,wr=0),rng,rd=0)
            np.testing.assert_allclose(m.product(g,y,[12]*3),a@y,rtol=0,atol=1e-10)
            w=rng.integers(-8191,8192,(7,3))
            np.testing.assert_allclose(m.product(g.swapaxes(-1,-2),w,[12]*3,14),a.T@w,atol=1e-9)

    def test_clipped_adc_against_scalar_loop(self):
        rng=np.random.default_rng(17)
        a=rng.normal(size=(2,67))
        g=m.read(m.program(a,30,rng),rng)
        v=rng.integers(-255,256,(67,2))
        y=m.product(g,v,[8,12])
        expected=np.zeros_like(y)
        for out in range(2):
            for j,cap in enumerate((8,12)):
                for sl,(nbits,weight) in enumerate([(9,32),(12,1)]):
                    used=min(nbits,cap)
                    for b in range(8):
                        current=sum(g[0,sl,out,i]*np.sign(x)*((abs(x)>>b)&1)
                                    for i,x in enumerate(v[:,j]))
                        fraction=min(abs(current)/(2**nbits-1),1)
                        code=int(fraction*(2**used-1)+.5)
                        expected[out,j]+=np.sign(current)*code*weight*2**(nbits-used+b)
        np.testing.assert_array_equal(y,expected)

    def test_overflow_and_rounding(self):
        y=np.array([[.5,-301.],[-1.5,51.],[255.9,511.]])
        raw,w=m.planes(y,8)
        recon=(raw.reshape(3,2,8)*w).sum(2)
        np.testing.assert_array_equal(recon,[[1,-300],[-2,50],[255,510]])

    def test_cost(self):
        np.testing.assert_array_equal(m.adc_bits(4,[8,12]),[[4,7],[4,7]])
        np.testing.assert_array_equal(m.adc_bits(150,[8,12]),[[8,8],[10,12]])
        self.assertEqual(m.cost(150,4,0,[12])[0,1],16*(150*(4+7)+4*(10+12)))

    def test_deflation_product(self):
        rng=np.random.default_rng(41)
        for n,d,bits in [(2,64,14),(64,2,8),(1,4,14),(4,1,8)]:
            x=rng.integers(-200,201,size=(n,3))
            g=rng.normal(size=(3,4,2,d,n))*3
            caps=[5,9,12]
            a=m.vpr_mv(g,x,caps,bits,0)
            check=np.hstack([m.product(g[j],x[:,j:j+1],[b],bits,0) for j,b in enumerate(caps)])
            np.testing.assert_array_equal(a,check)

    def test_trajectory(self):
        m.initialize()
        rows,_=m.run(('Iris',2,True))
        self.assertEqual(rows,m.run(('Iris',2,True))[0])
        for row in rows:
            self.assertAlmostEqual(row['error'],sum(row[f'err{i}'] for i in (1,2,3))/3)
            for i in (1,2,3):
                k=row[f'iter{i}']
                self.assertTrue(3<=k<=60)
                if row['policy']=='Fig3': self.assertEqual(k,12)
                if row['policy']=='REF': self.assertEqual(k,60)
                if row['policy'].startswith('SCH') and k<60:
                    self.assertTrue(3<=row[f'low{i}']<=k-3)

if __name__=='__main__':
    unittest.main()
