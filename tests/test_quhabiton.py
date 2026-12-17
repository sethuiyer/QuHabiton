import math
import random
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

from quhabiton import DAY, QuHabiton, QuHabitonQML, QuHabitonSystem, demo, load_system

ROOT = Path(__file__).resolve().parents[1]
START = date(2024, 8, 5)


class HabitTests(unittest.TestCase):
    def test_probability_is_one_component_of_a_normalized_state(self):
        for success, expected in [(False, 1 / 32), (True, 31 / 32)]:
            h = QuHabiton("Exercise", 7, 3)
            self.assertAlmostEqual(h.get_success_probability(), 0.5)
            for _ in range(30):
                h.update(success)
                miss, done = h.amplitudes()
                self.assertAlmostEqual(miss**2 + done**2, 1)
            self.assertAlmostEqual(h.get_success_probability(), expected)
            self.assertEqual(h.success_rate, int(success))
            rng = random.Random(33)
            measured = sum(h.measure(rng) for _ in range(10000)) / 10000
            self.assertAlmostEqual(measured, expected, delta=0.01)
            self.assertEqual(len(h.history), 30)

    def test_date_corrections_and_rolling_window(self):
        h = QuHabiton("Read")
        h.update(False, START)
        h.update(True, START)
        self.assertEqual(h.score, 5)
        self.assertEqual(len(h.history), 1)
        for n in range(30):
            h.update(False, START + (n + 10) * DAY)
        self.assertAlmostEqual(h.get_success_probability(), 1 / 32)
        self.assertAlmostEqual(h.success_rate, 1 / 31)
        self.assertEqual(h.score, 5)

    def test_links_use_peer_results_and_do_not_compound(self):
        exercise, study = QuHabiton("Exercise"), QuHabiton("Study")
        exercise.entangle(study, 0.7)
        self.assertEqual(study.entanglement["Exercise"], 0.7)
        self.assertAlmostEqual(exercise.get_success_probability(), 0.5)
        study.update(True, START)
        better = exercise.get_success_probability()
        self.assertGreater(better, 0.5)
        self.assertEqual(better, exercise.get_success_probability())
        study.update(False, START)
        self.assertLess(exercise.get_success_probability(), 0.5)
        study.entangle(exercise, 0)
        self.assertAlmostEqual(exercise.get_success_probability(), 0.5)
        self.assertFalse(study.links)

    def test_no_cross_habit_or_same_day_label_leakage(self):
        system = QuHabitonQML()
        a = system.add_habit("A")
        b = system.add_habit("B")
        a.entangle(b, 1)
        for h in (a, b):
            h.update(True, START)
            h.update(False, START + DAY)
        initial = list(system.training_rows())
        a.update(False, START)
        changed = list(system.training_rows())
        for i in (0, 1):
            self.assertEqual(initial[i][1], changed[i][1])
            self.assertEqual(initial[i][3], changed[i][3])
        self.assertNotEqual(initial[2][1], changed[2][1])
        self.assertNotEqual(initial[3][1], changed[3][1])

    def test_forecasting_preserves_history_scores_and_rng(self):
        system = demo()
        before = [(h.history.copy(), h.score) for h in system.habits.values()]
        state = system.rng.getstate()
        data = system.predict_future(7)
        self.assertEqual(data, system.predict_future(7))
        self.assertEqual(len(data), 7)
        self.assertTrue(all(len(row) == 4 and all(0 < p < 1 for p in row) for row in data))
        self.assertEqual(state, system.rng.getstate())
        self.assertEqual(before, [(h.history, h.score) for h in system.habits.values()])
        self.assertEqual(data, demo().predict_future(7))
        with self.assertRaises(ValueError):
            system.simulate_day(START)

    def test_bad_inputs(self):
        for args in [("", 5, 1), ("A", 0, 2), ("A", 11, 2), ("A", 3, 0), ("A", 3, 8)]:
            with self.assertRaises(ValueError):
                QuHabiton(*args)
        s = QuHabitonSystem()
        with self.assertRaises(ValueError):
            s.predict_future()
        h = s.add_habit("A")
        with self.assertRaises(ValueError):
            h.update("False")
        with self.assertRaises(ValueError):
            h.entangle(h, 1)
        with self.assertRaises(ValueError):
            h.entangle(QuHabiton("B"), math.nan)
        with self.assertRaises(ValueError):
            s.predict_future(-1)
        with self.assertRaises(ValueError):
            s.add_habit("A")

    def test_qml_rejects_empty_or_one_class_history_without_importing_qiskit(self):
        s = QuHabitonQML()
        h = s.add_habit("Exercise")
        with self.assertRaisesRegex(ValueError, "12 check-ins"):
            s.train_qml_model()
        for i in range(20):
            h.update(True, START + i * DAY)
        with self.assertRaisesRegex(ValueError, "both done and missed"):
            s.train_qml_model()


class TrackerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.db = Path(temp.name) / "private" / "habits.sqlite3"

    def cli(self, *args, error=False):
        cmd = [sys.executable, "-S", str(ROOT / "quhabiton.py"), "--db", str(self.db), *args]
        result = subprocess.run(cmd, check=False, text=True, capture_output=True, cwd=self.db.parents[1])
        self.assertEqual(result.returncode, 2 if error else 0, result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        return result.stderr if error else result.stdout

    def read(self):
        db = sqlite3.connect(self.db)
        self.addCleanup(db.close)
        return load_system(db)

    def test_demo_does_not_touch_the_database(self):
        self.assertEqual(self.cli(), self.cli("demo"))
        self.assertFalse(self.db.exists())
        self.cli("add", "Running")
        contents = self.db.read_bytes()
        self.cli("demo", "--seed", "2")
        self.assertEqual(contents, self.db.read_bytes())

    def test_real_cli_backfill_correct_clear_and_forecast_after_reopen(self):
        habit = "Read books"
        self.cli("add", habit, "--frequency", "3", "--difficulty", "7")
        self.assertIn("unlogged", self.cli("status"))
        self.cli("log", habit, "missed", "--date", "2024-03-01")
        for _ in range(2):
            self.cli("log", habit, "done", "--date", "2024-03-01")
        self.assertEqual(self.cli("history", habit).strip(), "2024-03-01 done")
        self.assertIn("7 points", self.cli("status"))
        self.assertIn("1/3 weekly goal", self.cli("log", habit, "done"))
        before = self.db.read_bytes()
        self.assertEqual(len(self.cli("forecast", "--days", "3").splitlines()), 4)
        self.assertEqual(before, self.db.read_bytes())
        self.cli("log", habit, "clear", "--date", "2024-03-01")
        self.assertEqual(self.read().habit(habit).history, {date.today(): True})

    def test_links_are_persistent_and_symmetric(self):
        for name in ["A", "B"]:
            self.cli("add", name)
        self.cli("log", "A", "done")
        self.cli("link", "B", "A", "0.7")
        self.assertGreater(self.read().habit("B").get_success_probability(), 0.5)
        self.cli("link", "A", "B", "0")
        self.assertFalse(self.read().habit("B").links)

    def test_invalid_commands_never_replace_the_ledger(self):
        self.cli("add", "Exercise")
        self.cli("log", "Exercise", "missed")
        before = self.db.read_bytes()
        for args in [
            ("log", "Missing", "done"),
            ("add", "Exercise"),
            ("add", "A", "--frequency", "8"),
            ("log", "Exercise", "done", "--date", "2099-10-01"),
            ("log", "Exercise", "done", "--date", "2024-02-31"),
            ("forecast", "--days", "32"),
            ("link", "Exercise", "Exercise", "0.4"),
        ]:
            self.cli(*args, error=True)
        self.assertEqual(self.db.read_bytes(), before)

    def test_missing_extras_and_sparse_data_give_actionable_errors(self):
        self.assertIn("requirements-lab.txt", self.cli("demo", "--qml", error=True))
        self.cli("add", "A")
        self.assertIn("12 check-ins", self.cli("forecast", "--qml", error=True))
        self.assertIn("requirements-lab.txt", self.cli("forecast", "--plot", "report.png", error=True))
