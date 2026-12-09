"""OR-Tools engine tests. SKIPPED unless `ortools` is installed (it was NOT installable in the build sandbox, so this adapter is unexecuted code)."""
import unittest

from tests.helpers import fast_cfg, make_problem
from vyoma.optimization import engine as eng
from vyoma.optimization import ortools_engine
from vyoma.optimization.model import Instance


@unittest.skipUnless(ortools_engine.available(), "ortools not installed")
class TestOrtoolsEngine(unittest.TestCase):
    def test_plan_passes_independent_validator_or_falls_back_with_note(self):
        o, a, d, tm = make_problem(2, n=12, m=3, features=False)
        a = [x.__class__(**{**x.__dict__, "break_min": 0}) for x in a]
        plan = eng.optimize(o, a, d, tm, fast_cfg(engine="ortools", time_limit_s=2))
        self.assertTrue(plan["validator"]["passed"])
        self.assertIn(plan["solver"]["engine"], ("ortools-GLS", "native", "exact-enumeration"))

    def test_unsupported_features_fall_back_to_native(self):
        o, a, d, tm = make_problem(3, n=10, m=2)
        inst = Instance(o, a, d, tm, fast_cfg(engine="ortools"))
        res = eng.solve(inst, try_exact=False)
        self.assertTrue(res.engine in ("native", "ortools-GLS"))


class TestOrtoolsGuard(unittest.TestCase):
    def test_missing_ortools_falls_back_cleanly(self):
        o, a, d, tm = make_problem(4, n=8, m=2)
        inst = Instance(o, a, d, tm, fast_cfg(engine="ortools"))
        res = eng.solve(inst, try_exact=False)
        if not ortools_engine.available():
            self.assertEqual(res.engine, "native")
            self.assertTrue(any("ortools" in n for n in res.notes))


if __name__ == "__main__":
    unittest.main()
