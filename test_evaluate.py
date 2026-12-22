"""Exercise the evaluation workflow without any survey records."""
from contextlib import redirect_stdout
from io import StringIO
import unittest
import pandas as pd
from evaluate import evaluate, split


class EvaluationChecks(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame([
            dict(clust=i, province=1+i%5, ur=1+i%2, member=1+(i+j)%7,
                 pov_jan=100 if j==0 else 0)
            for i in range(40) for j in range(4)
        ])

    def test_clusters_are_disjoint(self):
        a, b = split(self.frame)
        self.assertFalse(set(self.frame.clust.iloc[a]) & set(self.frame.clust.iloc[b]))
        self.assertEqual(len(a)+len(b), len(self.frame))

    def test_reject_invalid_input(self):
        for key, value in [('pov_jan', 1), ('member', None)]:
            frame = self.frame.copy()
            frame.loc[0, key] = value
            with self.assertRaises(ValueError):
                split(frame)

    def test_evaluation_ignores_extra_fields(self):
        def report(frame):
            output = StringIO()
            with redirect_stdout(output):
                evaluate(frame)
            return output.getvalue()
        base = report(self.frame)
        self.assertIn('Balanced logistic regression', base)
        self.assertIn('Neural network', base)
        self.assertEqual(base, report(self.frame.assign(extra=self.frame.pov_jan)))
