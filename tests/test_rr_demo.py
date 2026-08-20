# Tests for the Rolls-Royce branded turbofan engine health monitoring demo.

from os.path import dirname, join
import sys
import tempfile
import unittest

sys.path.append(join(dirname(__file__), ".."))

import matplotlib

matplotlib.use("Agg")

from rr_demo import branding
from rr_demo.data import FleetData, simulate_fleet
from rr_demo.health import fit_health_index
from rr_demo.model import TurbofanDegradation
from rr_demo.prognostics import predict_engine
from rr_demo.run_demo import main


class TestRRDemo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fleet = FleetData(
            frame=simulate_fleet(n_units=4, seed=3),
            source="synthetic",
            dataset="FD001",
        )
        cls.health_model = fit_health_index(cls.fleet.frame)

    def test_branding(self):
        self.assertEqual(branding.RR_BLUE, "#10069F")
        self.assertTrue(branding.PRODUCT_NAME.startswith("Rolls-Royce"))
        self.assertTrue(branding.LOGO_PATH.is_file())

    def test_offline_fleet(self):
        self.assertEqual(list(self.fleet.units), [1, 2, 3, 4])
        engine = self.fleet.engine(1)
        self.assertGreater(len(engine), 50)
        self.assertEqual(engine["cycle"].iloc[0], 1)

    def test_health_index_decreases(self):
        health = self.health_model.smoothed(self.fleet.engine(1))
        self.assertGreater(health[0], health[-1])

    def test_model_reaches_end_of_life(self):
        model = TurbofanDegradation()
        x = model.initialize()
        for _ in range(2000):
            x = model.next_state(x, model.InputContainer({}), 1)
            if model.threshold_met(x)["EOL"]:
                break
        self.assertTrue(model.threshold_met(x)["EOL"])
        self.assertAlmostEqual(model.event_state(x)["EOL"], 0, places=2)

    def test_predict_engine(self):
        forecast = predict_engine(
            self.fleet.engine(1),
            self.health_model,
            inspection_fraction=0.6,
            n_samples=15,
        )
        self.assertGreaterEqual(forecast.rul_mean, 0)
        self.assertLessEqual(forecast.rul_lower, forecast.rul_upper)
        self.assertGreater(forecast.rul_samples.size, 0)
        self.assertEqual(len(forecast.forecast_cycles), len(forecast.forecast_health))

    def test_cli_offline(self):
        with tempfile.TemporaryDirectory() as out:
            main(["--offline", "--units", "1", "--samples", "15", "--output-dir", out])
            from os import listdir

            written = listdir(out)
            self.assertIn("engine_001_degradation.png", written)
            self.assertIn("fleet_rul.png", written)


def main_test():
    load_test = unittest.TestLoader()
    runner = unittest.TextTestRunner()
    print("\n\nTesting Rolls-Royce Engine Health Monitor demo")
    result = runner.run(load_test.loadTestsFromTestCase(TestRRDemo)).wasSuccessful()

    if not result:
        raise Exception("Failed test")


if __name__ == "__main__":
    main_test()
