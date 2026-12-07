import os
import tempfile
import unittest

from analyzer.preprocess import clean_text
from analyzer.model import train_model, load_model, predict_texts
from analyzer.database import get_connection, save_predictions, load_feedback, sentiment_summary

DATA = "sample_data/labeled_feedback.csv"
EXTRA = "sample_data/synthetic_feedback.csv"


class PreprocessTests(unittest.TestCase):
    def test_lowercase_and_symbols(self):
        self.assertEqual(clean_text("GREAT product!!! :)"), "great product")

    def test_removes_links(self):
        self.assertEqual(clean_text("see https://example.com now"), "see now")

    def test_keeps_negation_words(self):
        self.assertIn("not", clean_text("Not good"))

    def test_non_string_returns_empty(self):
        self.assertEqual(clean_text(None), "")


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.model_path = os.path.join(cls.tmp, "m.joblib")
        train_model(DATA, EXTRA, cls.model_path)
        cls.model = load_model(cls.model_path)

    def test_predict_returns_label_and_confidence(self):
        result = predict_texts(self.model, ["I love this, it is great"])
        label, conf = result[0]
        self.assertIn(label, ("negative", "neutral", "positive"))
        self.assertTrue(0 <= conf <= 1)

    def test_clear_cases(self):
        results = predict_texts(self.model, ["Excellent and amazing", "Terrible and awful"])
        self.assertEqual(results[0][0], "positive")
        self.assertEqual(results[1][0], "negative")


class DatabaseTests(unittest.TestCase):
    def test_save_and_summary(self):
        path = os.path.join(tempfile.mkdtemp(), "t.db")
        conn = get_connection(path)
        save_predictions(conn, ["a", "b", "c"],
                         [("positive", 0.9), ("positive", 0.8), ("negative", 0.7)], "x.csv")
        self.assertEqual(len(load_feedback(conn)), 3)
        summary = sentiment_summary(conn).set_index("sentiment")
        self.assertEqual(summary.loc["positive", "count"], 2)
        conn.close()


if __name__ == "__main__":
    unittest.main()
