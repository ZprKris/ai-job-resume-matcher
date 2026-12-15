import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from matcher.data import prepare_data, split_data
from matcher.features import PairFeatures, keyword_scores
from train import choose_threshold, metrics


def fixture():
    rows = []
    for i in range(40):
        for good in [True, False]:
            rows.append({"resume": f"Candidate {i} Python SQL data engineering analytics experience",
                "jd": "Python SQL data engineering analytics role" if good else "Nursing patient clinical hospital care position",
                "label": "Good Fit" if good else "No Fit"})
    return pd.DataFrame(rows)


class PipelineTests(unittest.TestCase):
    def test_cleaning_conflicts_and_binary_filter(self):
        base = fixture()
        conflicting = base.iloc[[0]].copy()
        conflicting.label = "No Fit"
        potential = base.iloc[[1]].copy()
        potential.label = "Potential Fit"
        frame, summary = prepare_data(pd.concat([base, base.iloc[[2]], conflicting, potential]))
        self.assertEqual(len(frame), 79)
        self.assertEqual(summary["conflicting_rows_removed"], 2)
        self.assertEqual(set(frame.label), {"Good Fit", "No Fit"})
        self.assertFalse(frame.duplicated(["resume_group", "job_group"]).any())

    def test_group_split_is_disjoint_and_reproducible(self):
        frame, _ = prepare_data(fixture())
        parts = split_data(frame)
        self.assertEqual(sum(map(len, parts)), len(frame))
        for i, part in enumerate(parts):
            self.assertEqual(part.target.nunique(), 2)
            for other in parts[i + 1:]:
                self.assertFalse(set(part.resume_group) & set(other.resume_group))
        for a, b in zip(parts, split_data(frame)):
            self.assertEqual(a.pair_id.tolist(), b.pair_id.tolist())

    def test_features_use_training_vocabulary_and_interactions(self):
        frame, _ = prepare_data(fixture())
        features = PairFeatures(100)
        matrix = features.fit_transform(frame)
        model = LogisticRegression().fit(matrix, frame.target)
        self.assertGreater(metrics(frame.target, model.predict(matrix))["f1"], .9)
        probe = pd.DataFrame([{"resume": "xyzunseentoken", "jd": "xyzunseentoken"}])
        features.transform(probe)
        self.assertNotIn("xyzunseentoken", features.vectorizer_.vocabulary_)
        self.assertEqual(matrix.shape[1], 4 * len(features.vectorizer_.vocabulary_) + 2)

    def test_baseline_and_zero_division(self):
        frame = pd.DataFrame([{"resume": "python sql", "jd": "python sql"},
                              {"resume": "", "jd": "the and"}])
        np.testing.assert_equal(keyword_scores(frame), [1., 0.])
        self.assertEqual(metrics([0, 1], [0, 0])["precision"], 0)
        threshold = choose_threshold([0, 1], np.array([.2, .8]))
        self.assertTrue(.2 < threshold <= .8)

    def test_missing_columns_and_small_groups(self):
        with self.assertRaises(ValueError):
            prepare_data(pd.DataFrame({"text": ["bad schema"]}))
        frame, _ = prepare_data(fixture().head(10))
        with self.assertRaises(ValueError):
            split_data(frame)


if __name__ == "__main__":
    unittest.main()
