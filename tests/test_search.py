import unittest

from batchmargin.search import Probe, search_doubling, search_estimate


class SearchTests(unittest.TestCase):
    def test_both_find_the_boundary(self):
        for search in (search_estimate, search_doubling):
            with self.subTest(search=search):
                def check(batch, phase):
                    reserved = batch * 100
                    return Probe("ok" if reserved <= 9700 else "over_budget", reserved, 9700)

                self.assertEqual(search(check, 384), 97)

    def test_doubling_starts_small_and_brackets(self):
        probes = []

        def check(batch, phase):
            probes.append(batch)
            return Probe("ok" if batch <= 5 else "oom", None, 100)

        self.assertEqual(search_doubling(check, 384), 5)
        self.assertEqual(probes[:4], [1, 2, 4, 8])

    def test_estimate_backs_off_after_a_memory_jump(self):
        def check(batch, phase):
            reserved = batch * 100 + (1500 if batch >= 60 else 0)
            return Probe("ok" if reserved <= 9700 else "over_budget", reserved, 9700)

        self.assertEqual(search_estimate(check, 384), 82)

    def test_caps_and_no_fit(self):
        for search in (search_estimate, search_doubling):
            with self.subTest(search=search):
                self.assertEqual(search(lambda batch, phase: Probe("ok", batch, 100), 3), 3)
                self.assertEqual(search(lambda batch, phase: Probe("oom", None, 100), 3), 0)


if __name__ == "__main__":
    unittest.main()
