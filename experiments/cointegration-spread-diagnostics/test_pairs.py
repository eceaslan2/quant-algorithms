import unittest
import numpy as np
from pairs import (FormationFit, residual_df_t, fit_formation, spread_from_fit,
                   simulate_pair, forecast_errors, null_cutoffs)
from run_experiment import evaluate, summarize, FORMATION, TOTAL, SCENARIOS, CALIBRATION, EVALUATION


class PairTests(unittest.TestCase):
    def test_exact_ols(self):
        x=np.array([0.,2.,1.,3.,4.,6.,5.,7.])
        residual=np.array([1.,-1.,-1.,1.,1.,-1.,-1.,1.])
        f=fit_formation(x, 2+3*x+residual)
        self.assertAlmostEqual(f.intercept,2)
        self.assertAlmostEqual(f.beta,3)

    def test_df_manual(self):
        s=np.array([1.,2.,-1.,.5,2.,-.3])
        x=s[:-1]; y=np.diff(s)
        gamma=(x@y)/(x@x)
        se=np.sqrt(np.sum((y-gamma*x)**2)/(len(y)-1)/(x@x))
        self.assertAlmostEqual(residual_df_t(s),gamma/se)

    def test_seed_deterministic(self):
        for scenario in SCENARIOS:
            a=simulate_pair(1,scenario)
            b=simulate_pair(1,scenario)
            for x,y in zip(a,b):
                np.testing.assert_array_equal(x,y)

    def test_break_identical_formation(self):
        x,y=simulate_pair(22,"cointegrated")
        xb,yb=simulate_pair(22,"slope_break")
        np.testing.assert_array_equal(x,xb)
        np.testing.assert_array_equal(y[:FORMATION],yb[:FORMATION])
        self.assertFalse(np.array_equal(y[FORMATION:],yb[FORMATION:]))

    def test_formation_fit_future_invariance(self):
        x,y=simulate_pair(23,"cointegrated")
        f=fit_formation(x[:FORMATION],y[:FORMATION])
        y[FORMATION:]+=1000
        self.assertEqual(f,fit_formation(x[:FORMATION],y[:FORMATION]))

    def test_nonleaking_forecast_hand_calculation(self):
        fit=FormationFit(0.,0.,-4.,.9,.5)
        x=np.arange(6.)
        y=np.array([1.,2.,3.,4.,5.,6.])
        a,b,skill=forecast_errors(x,y,4,fit)
        self.assertAlmostEqual(a,(3**2+3.5**2)/2)
        self.assertEqual(b,1.)
        self.assertAlmostEqual(skill,1-a/b)

    def test_correlation_null_high(self):
        x,y=simulate_pair(71,"correlated_null")
        f=fit_formation(x[:FORMATION],y[:FORMATION])
        self.assertGreater(f.return_correlation,.8)

    def test_cutoffs_reproducible(self):
        a=null_cutoffs(range(100,130))
        self.assertEqual(a,null_cutoffs(range(100,130)))
        self.assertLess(a[0],0.); self.assertTrue(-1<a[1]<1)

    def test_invalid_inputs(self):
        for x,y in [([1,1,1,1],[1,2,3,4]),([1,2,3,4],[1,2,3,np.nan]),([1,2,3,4],[1,2])]:
            with self.assertRaises(ValueError): fit_formation(x,y)
        with self.assertRaises(ValueError): residual_df_t([0,0,0,0])
        with self.assertRaises(ValueError): simulate_pair(1,"unknown")

    def test_separate_calibration_and_evaluation(self):
        self.assertTrue(set(CALIBRATION).isdisjoint(EVALUATION))

    def test_selection_not_conditioned_on_holdout(self):
        a=evaluate("cointegrated",83,-3.3,.8)
        b=evaluate("slope_break",83,-3.3,.8)
        for key in ["beta","df_t","phi","correlation","df_accept","corr_accept","corr_80_accept"]:
            self.assertEqual(a[key],b[key])

    def test_summary_accounting(self):
        rows=[evaluate(s,seed,-3.3,.9) for s in SCENARIOS for seed in range(2)]
        summary=summarize(rows)
        self.assertEqual(len(summary),12)
        for r in summary:
            self.assertEqual(r["paths"],2)
            self.assertEqual(r["acceptance_rate"],r["accepted"]/2)
            if r["gate"]=="No gate": self.assertEqual(r["accepted"],2)

if __name__=="__main__":
    unittest.main()
