import unittest
import joblib
import pandas as pd
import numpy as np
from streamlit.testing.v1 import AppTest

from src.data import clean, FEATURES, MODELS, REPORTS, ROOT, TARGET, DATA
from src.model import profile, score, pipelines
from train import metrics, split


class ProjectTests(unittest.TestCase):
    def test_bad_source_values(self):
        raw = pd.DataFrame([[2, 5, 10, 12, 13], [2, 5, 10, 12, 13],
                            [9, -1, 14, None, 0], [4, 3, 19, 19, 21]],
                           columns=["studytime", "absences", "G1", "G2", "G3"])
        d, audit = clean(raw)
        self.assertEqual((len(d), audit["duplicates"], audit["invalid"]), (2, 1, 3))
        self.assertEqual(d.final_grade.tolist(), [65, 0])
        self.assertEqual(d.isna().sum().sum(), 3)

    def test_conversions(self):
        for h, band in [(0, 1), (2/7, 2), (5/7, 3), (10/7, 3), (2, 4)]:
            self.assertEqual(profile(h, 95, 50, 70, 75).iloc[0].tolist(), [band, 3, 70, 75])

    def test_invalid_inputs(self):
        for i, val in [(0, -1), (0, 25), (1, 101), (2, 0), (2, 1.5),
                       (3, np.nan), (4, 104), (1, 0)]:
            args = [1, 95, 100, 70, 75]
            args[i] = val
            with self.assertRaises(ValueError):
                profile(*args)

    def test_group_isolation(self):
        data = pd.read_csv(DATA / "course.csv")
        fit, test, groups = split(data)
        self.assertTrue(set(groups.iloc[fit]).isdisjoint(groups.iloc[test]))
        self.assertNotIn(TARGET, FEATURES)

    def test_persisted_metrics_and_imputation(self):
        data = pd.read_csv(DATA / "course.csv")
        held = data.iloc[split(data)[1]]
        expected = pd.read_csv(REPORTS / "metrics.csv", index_col=0)
        for name, _ in pipelines():
            model = joblib.load(MODELS / (name.lower().replace(" ", "_") + ".joblib"))
            actual = metrics(held[TARGET], score(model, held[FEATURES]))
            for key, val in actual.items():
                self.assertAlmostEqual(expected.loc[name, key], val)
            missing = held[FEATURES].iloc[:1].assign(study_band=np.nan, absences=np.nan)
            self.assertTrue(np.isfinite(score(model, missing)).all())

    def test_multiple_profiles(self):
        model = joblib.load(MODELS / "linear_regression.joblib")
        inputs = [(0, 90, 100, 0, 0), (1, 95, 100, 70, 75), (2, 100, 100, 100, 100)]
        predictions = score(model, pd.concat([profile(*v) for v in inputs]))
        self.assertEqual(predictions.round(1).tolist(), [0, 77.6, 100])

    def test_streamlit(self):
        app = AppTest.from_file(str(ROOT / "app/main.py"), default_timeout=60).run()
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any("77.6" in item.value for item in app.markdown))
        app.number_input[1].set_value(0.).run()
        app.button[0].click().run()
        self.assertTrue(app.error)
        self.assertFalse(app.exception)
