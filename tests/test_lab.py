import math
import os
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from quhabiton import QuHabitonSystem, demo

os.environ.setdefault("MPLBACKEND", "Agg")


@unittest.skipUnless(
    all(find_spec(m) for m in ("ripser", "networkx", "matplotlib")), "needs plot extras"
)
class PlotTests(unittest.TestCase):
    def test_real_and_degenerate_reports(self):
        from quhabiton_lab import habit_map, intervals

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "report.png"
            for count in (1, 2, 4):
                system = QuHabitonSystem(n_dimensions=1)
                for i in range(count):
                    system.add_habit(str(i))
                self.assertFalse(intervals(habit_map(system)))
                system.plot(path, days=1)
                self.assertTrue(path.read_bytes().startswith(b"\x89PNG"))
            s = demo()
            bars = intervals(habit_map(s))
            self.assertTrue(bars)
            self.assertTrue(all(math.isfinite(d) and d > b for _, b, d in bars))
            s.plot(path)
            self.assertGreater(path.stat().st_size, 1000)


@unittest.skipUnless(find_spec("qiskit_machine_learning"), "needs Qiskit extras")
class QuantumTests(unittest.TestCase):
    def test_real_vqc_training_and_predictions(self):
        system = demo(days=5)
        before = list(system.training_rows())
        count, baseline, vqc = system.train_qml_model()
        self.assertEqual(count, 4)
        self.assertTrue(0 <= baseline <= 1 and 0 <= vqc <= 1)
        self.assertGreater(system.qml_model.ansatz.num_parameters, 0)
        self.assertEqual(system.qml_model.num_qubits, 5)
        predictions = system.predict_future(days=3)
        self.assertEqual(len(predictions), 3)
        self.assertTrue(all(len(row) == 4 for row in predictions))
        self.assertTrue(all(0 <= p <= 1 for row in predictions for p in row))
        self.assertEqual(before, list(system.training_rows()))
