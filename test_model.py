import unittest
import pandas as pd
from model import build, split_data, TARGET, EXCLUDE


class PipelineTest(unittest.TestCase):
    def test_split(self):
        train, test, labels, truth = split_data()
        self.assertTrue(train.index.intersection(test.index).empty)
        self.assertEqual(set(labels), set(truth))
        self.assertFalse(set([TARGET, *EXCLUDE]).intersection(train.columns))
        pd.testing.assert_frame_equal(test, split_data()[1])
        self.assertTrue(train.merge(test, how="inner").empty)
        self.assertEqual(pd.concat([train, test])["Monthly Income"].nunique(), 5)

    def test_unseen_category(self):
        train, test, labels, _ = split_data()
        fitted = build().fit(train, labels)
        example = test.head(1).copy()
        example[example.select_dtypes(exclude="number").columns[0]] = "unseen"
        self.assertIn(fitted.predict(example)[0], set(labels))
