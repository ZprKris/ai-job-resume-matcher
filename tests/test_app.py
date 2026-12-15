"""Exercise the real Streamlit form after training, without a browser."""
import importlib.util
import unittest
from pathlib import Path


@unittest.skipUnless(importlib.util.find_spec("streamlit") and Path("artifacts/model.joblib").exists(),
                     "Requires Streamlit and a trained model")
class AppTests(unittest.TestCase):
    def test_prediction_and_input_validation(self):
        from streamlit.testing.v1 import AppTest
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(app_path), default_timeout=60).run()
        self.assertEqual(len(app.exception), 0)
        app.button[0].click().run()
        self.assertTrue(any("20 characters" in item.value for item in app.warning))
        app.text_area[0].input("Python SQL data analyst with five years of pandas, statistics and reporting experience.")
        app.text_area[1].input("Seeking a data analyst with Python, SQL, pandas and statistical reporting experience.")
        app.button[0].click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any(item.value in ["Good Match", "Bad Match"] for item in app.subheader))
        self.assertTrue(any(item.label == "Good Match model score" for item in app.metric))
