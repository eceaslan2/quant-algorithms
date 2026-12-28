import math
import unittest
from volatility import forecasts, synthetic_returns, qlike, oracle_excess, annualized_vol_pp_error, FLOOR
from run_experiment import evaluate_path, summarize, SCENARIOS, METRICS, N, WARMUP


class ForecastTests(unittest.TestCase):
    def test_exact_hand_calculation(self):
        ewma, rolling = forecasts([1., 2., 3., 4.], decay=.5, window=2, warmup=2)
        self.assertEqual(ewma, [2.5, 5.75])
        self.assertEqual(rolling, [2.5, 6.5])

    def test_initialization_uses_full_warmup_for_ewma(self):
        e, r = forecasts([1., 2., 3., 4.], decay=.5, window=2, warmup=3)
        self.assertAlmostEqual(e[0], 14/3)
        self.assertEqual(r[0], 6.5)

    def test_future_suffix_does_not_change_prefix(self):
        r = [0.01, -.02, .03, -.01, .005, .045]
        a = forecasts(r, window=2, warmup=3)
        b = forecasts(r + [4., -3.], window=2, warmup=3)
        for old, new in zip(a, b):
            self.assertEqual(old, new[:len(old)])

    def test_same_day_shock_not_in_current_forecast(self):
        original = forecasts([1.,2.,3.,4.,5.], window=2, warmup=2)
        shocked = forecasts([1.,2.,300.,4.,5.], window=2, warmup=2)
        for old, new in zip(original, shocked):
            self.assertEqual(old[0], new[0])
            self.assertNotEqual(old[1], new[1])

    def test_floor(self):
        e, r = forecasts([0.] * 10, window=2, warmup=3)
        self.assertEqual(e, [FLOOR]*7)
        self.assertEqual(r, [FLOOR]*7)

    def test_constant_magnitude_returns(self):
        e, r = forecasts([.01, -.01]*10, window=4, warmup=6)
        for estimate in e+r:
            self.assertAlmostEqual(estimate, 0.0001)

    def test_invalid_inputs(self):
        invalid = (
            {"decay": 1.}, {"decay": 0.}, {"decay": float("nan")},
            {"window": 0}, {"window": 4, "warmup": 3},
            {"window": 1, "warmup": 5},
        )
        for kw in invalid:
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                forecasts([1., 2., 3., 4.], **({"window": 2, "warmup": 2} | kw))
        with self.assertRaises(ValueError):
            forecasts([1., 2., float("nan")], window=2, warmup=2)

    def test_synthetic_deterministic(self):
        for scenario in SCENARIOS:
            self.assertEqual(synthetic_returns(100, 19, scenario),
                             synthetic_returns(100, 19, scenario))
            self.assertNotEqual(synthetic_returns(100, 19, scenario),
                                synthetic_returns(100, 20, scenario))

    def test_known_latent_variance_states(self):
        _, steady = synthetic_returns(1000, 7, "stationary")
        _, switch = synthetic_returns(1000, 7, "switching")
        self.assertEqual(set(steady), {.01**2})
        self.assertEqual(set(switch), {.007**2, .024**2})

    def test_invalid_simulation(self):
        for n, scenario in [(0, "stationary"), (10, "bad")]:
            with self.assertRaises(ValueError):
                synthetic_returns(n, 1, scenario)

    def test_qlike(self):
        self.assertAlmostEqual(qlike(.0001, .0002), math.log(.0001)+2)
        with self.assertRaises(ValueError):
            qlike(0., .0002)
        with self.assertRaises(ValueError):
            qlike(.0001, -.1)

    def test_oracle_and_units(self):
        self.assertAlmostEqual(oracle_excess(.0001, .0001), 0.)
        self.assertGreater(oracle_excess(.0002, .0001), 0.)
        self.assertGreater(oracle_excess(.00005, .0001), 0.)
        self.assertAlmostEqual(annualized_vol_pp_error(.0004, .0001), math.sqrt(252))

    def test_evaluation_alignment_and_summary(self):
        rows = [evaluate_path(s, seed) for s in SCENARIOS for seed in (1, 2)]
        result = summarize(rows)
        self.assertEqual(len(result), len(SCENARIOS)*len(METRICS))
        for row in result:
            self.assertEqual(row["forecasts_per_model"], 2*(N-WARMUP))
            self.assertAlmostEqual(row["paired_delta"], row["ewma"]-row["rolling"])
            self.assertLessEqual(row["ci_low"], row["paired_delta"])
            self.assertGreaterEqual(row["ci_high"], row["paired_delta"])


if __name__ == "__main__":
    unittest.main()
