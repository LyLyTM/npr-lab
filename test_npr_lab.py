import unittest
from fractions import Fraction as F
import npr_lab as m


class TestNpr(unittest.TestCase):
    def test_auc_gap(self):
        gap, cut = m.auc_gap()
        self.assertEqual(gap, F(32, 1000))
        self.assertAlmostEqual(float(cut), 0.242424, places=6)

    def test_rounding_band(self):
        lo, hi = m.auc_rounding_band()
        self.assertEqual((lo, hi), (F(31, 1000), F(33, 1000)))

    def test_macro_sum(self):
        self.assertEqual(m.macro_sum_gap(), F(18144, 1000))

    def test_token(self):
        remain, saved = m.token_remaining()
        self.assertEqual(remain, F(10, 23))
        self.assertAlmostEqual(float(saved), 0.565217, places=6)

    def test_implied_ratio(self):
        self.assertAlmostEqual(float(m.implied_label_doc_ratio()), 156.861, places=3)

    def test_f1_ratios(self):
        rel, cal_gen, raw_gen = m.f1_ratios()
        self.assertAlmostEqual(float(rel), 0.611111, places=6)
        self.assertAlmostEqual(float(cal_gen), 2.9367, places=4)
        self.assertAlmostEqual(float(raw_gen), 1.8228, places=4)

    def test_f1_floor(self):
        self.assertAlmostEqual(float(m.f1_component_floor()), 0.13122, places=5)

    def test_calib_decisions(self):
        self.assertEqual(m.calib_label_decisions(), 11340)

    def test_no_positive(self):
        self.assertAlmostEqual(m.prob_label_no_positive(0.01), 0.8179, places=4)
        self.assertAlmostEqual(m.prob_label_no_positive(0.05), 0.3585, places=4)
        self.assertAlmostEqual(m.prob_label_no_positive(0.10), 0.1216, places=4)

    def test_expected_positives(self):
        self.assertEqual(m.expected_positives_per_label(F(1, 100)), F(1, 5))

    def test_sign(self):
        self.assertEqual(m.sign_test_all_wins(7), F(1, 128))

    def test_label_range(self):
        self.assertAlmostEqual(567 / 11, 51.545, places=3)


if __name__ == "__main__":
    unittest.main()
