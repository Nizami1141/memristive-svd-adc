"""Independent arithmetic checks. Run with python -m unittest -v."""
import unittest
import msvd as m
import numpy as np

class TestMSVD(unittest.TestCase):
    def test_source_spectra(self):
        a=m.load_data()
        s=np.linalg.svd(a['Iris'],compute_uv=False)
        np.testing.assert_allclose(s,[25.0899,6.0079,3.4205,1.8785],atol=.00005)
        s=np.linalg.svd(a['Digits'],compute_uv=False)
        self.assertAlmostEqual((s[1]/s[0])**2,.91458887537,places=9)
        with np.load(m.ROOT/'matrices.npz') as f:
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

    def test_stop_and_cost(self):
        mask=np.array([[1,0],[0,0],[1,1],[1,0],[0,0]],bool)
        np.testing.assert_array_equal(m.first(m.consecutive(mask)),[4,5])
        np.testing.assert_array_equal(m.adc_bits(4,[8,12]),[[4,7],[4,7]])
        np.testing.assert_array_equal(m.adc_bits(150,[8,12]),[[8,8],[10,12]])
        self.assertEqual(m.cost(150,4,[12])[0,0],16*(150*(4+7)+4*(10+12)))

    def test_replay(self):
        a=m.load_data()['Iris']
        self.assertEqual(m.iris_check(a,2),m.iris_check(a,2))
        self.assertNotEqual(m.iris_check(a,2),m.iris_check(a,3))

if __name__=='__main__':
    unittest.main()

