"""QuHabiton: a local habit tracker with optional quantum and topology experiments."""

from __future__ import annotations

import argparse
import math
import random
import sqlite3
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path

DAY = timedelta(days=1)


class QuHabiton:
    """One observation per day. Unobserved days carry no evidence."""

    def __init__(self, name, difficulty=5, frequency=7):
        if not name.strip() or name != name.strip() or not name.isprintable():
            raise ValueError("Use a nonempty habit name without surrounding whitespace.")
        if type(difficulty) is not int or not 1 <= difficulty <= 10:
            raise ValueError("Difficulty must be an integer from 1 to 10.")
        if type(frequency) is not int or not 1 <= frequency <= 7:
            raise ValueError("Weekly frequency must be an integer from 1 to 7.")
        self.name = name
        self.difficulty = difficulty
        self.frequency = frequency
        # Keep the original visual metaphors separate from the probabilities.
        self.spin = 1 / (1 + math.exp(-frequency / difficulty))
        self.charge = (frequency - difficulty) / 10
        self.history: dict[date, bool] = {}
        self.links: dict[QuHabiton, float] = {}

    def update(self, success: bool, day: date | None = None):
        """Record or correct a day. Undated calls advance the in-memory simulation."""
        if type(success) is not bool:
            raise ValueError("A check-in must be True or False.")
        if day is None:
            day = max(self.history) + DAY if self.history else date.today()
        if type(day) is not date:
            raise ValueError("A check-in needs a calendar date.")
        self.history[day] = success

    @property
    def success_rate(self):
        return sum(self.history.values()) / len(self.history) if self.history else 0.0

    @property
    def score(self):
        """One difficulty-weighted reward per actual completion."""
        return self.difficulty * sum(self.history.values())

    def entangle(self, other_habit, strength):
        """Couple the estimates symmetrically. Zero removes the link."""
        if self.name == other_habit.name:
            raise ValueError("Choose two different habits to link.")
        if not 0 <= strength <= 1:
            raise ValueError("Link strength must be between 0 and 1.")
        for first, second in ((self, other_habit), (other_habit, self)):
            if strength:
                first.links[second] = strength
            else:
                first.links.pop(second, None)

    @property
    def entanglement(self):
        return {peer.name: weight for peer, weight in self.links.items()}

    def _recent(self, before):
        # Exclude even same-day observations when reconstructing training features.
        dates = sorted(d for d in self.history if before is None or d < before)
        return [(d, self.history[d]) for d in dates[-30:]]

    @staticmethod
    def _rate(recent):
        # A uniform Beta(1, 1) prior keeps both outcomes possible.
        return (1 + sum(done for _, done in recent)) / (2 + len(recent))

    def features(self, day=None):
        """Five inputs in [0, 1], built entirely from the past."""
        recent = self._recent(day)
        base = self._rate(recent)
        weekday = base
        if day is not None:
            matches = [done for d, done in recent if d.weekday() == day.weekday()]
            # Shrink a sparse weekday estimate towards the habit's overall rate.
            weekday = (sum(matches) + 4 * base) / (len(matches) + 4)

        # Read peers' independent rates, never their coupled estimates. This
        # also makes cycles safe and the result independent of update order.
        shift = sum(
            weight * (peer._rate(peer._recent(day)) - 0.5) for peer, weight in self.links.items()
        )
        coupling = shift / max(1.0, sum(self.links.values()))
        return self.difficulty / 10, self.frequency / 7, base, weekday, 0.5 + coupling

    def amplitudes(self, day=None):
        """Return the normalized (miss, done) amplitudes of a simulated qubit."""
        _, _, _, p, peer = self.features(day)
        # |peer - 1/2| <= 1/2. Bounded influence keeps p strictly inside (0, 1).
        p += (peer - 0.5) * p * (1 - p)
        return math.sqrt(1 - p), math.sqrt(p)

    @property
    def amplitude(self):
        """Success component for callers using the original single-amplitude API."""
        return self.amplitudes()[1]

    def get_success_probability(self, day=None):
        return abs(self.amplitudes(day)[1]) ** 2

    def measure(self, rng=None, day=None):
        return (rng or random).random() < self.get_success_probability(day)


class QuHabitonSystem:
    def __init__(self, n_dimensions=5, seed=None):
        if type(n_dimensions) is not int or n_dimensions < 1:
            raise ValueError("Use at least one dimension.")
        self.habits: dict[str, QuHabiton] = {}
        self.n_dimensions = n_dimensions
        self.rng = random.Random(seed)

    def add_habit(self, name, difficulty=5, frequency=7):
        if name in self.habits:
            raise ValueError(f"There's already a habit called {name!r}.")
        habit = QuHabiton(name, difficulty, frequency)
        self.habits[name] = habit
        return habit

    def habit(self, name):
        if name not in self.habits:
            raise ValueError(f"Unknown habit {name!r}. Use 'status' to list your habits.")
        return self.habits[name]

    def entangle_habits(self, habit1_name, habit2_name, strength):
        self.habit(habit1_name).entangle(self.habit(habit2_name), strength)

    def _next_day(self):
        latest = max((d for h in self.habits.values() for d in h.history), default=None)
        return latest + DAY if latest else date.today()

    def simulate_day(self, day=None):
        """Sample all outcomes from one snapshot. Only the in-memory demo uses this."""
        day = day or self._next_day()
        if any(day in h.history for h in self.habits.values()):
            raise ValueError("Simulation would replace an existing observation.")
        outcomes = {h.name: h.measure(self.rng, day) for h in self.habits.values()}
        for name, done in outcomes.items():
            self.habits[name].update(done, day)
        return outcomes

    def _forecast_dates(self, days, start):
        if not self.habits or type(days) is not int or not 1 <= days <= 31:
            raise ValueError("Forecasts need a habit and a horizon of 1 to 31 days.")
        start = start or self._next_day()
        return [start + i * DAY for i in range(days)]

    def predict_future(self, days=4, start=None):
        """P(done | check-in), one row per date, columns in habit insertion order."""
        return [
            [h.get_success_probability(day) for h in self.habits.values()]
            for day in self._forecast_dates(days, start)
        ]

    def plot(self, path, start=None, days=4):
        from quhabiton_lab import plot_report

        start = start or self._next_day()
        plot_report(self, path, start, self.predict_future(days, start))

    def visualize_bloch_sphere(self):
        from quhabiton_lab import show_panel

        show_panel(self, "bloch")

    def visualize_entanglement(self):
        from quhabiton_lab import show_panel

        show_panel(self, "links")

    def visualize_manifold(self):
        from quhabiton_lab import show_panel

        show_panel(self, "map")

    def visualize_topology(self):
        from quhabiton_lab import show_panel

        show_panel(self, "topology")


class QuHabitonQML(QuHabitonSystem):
    """Use the deterministic baseline until a VQC has explicitly been fitted."""

    def __init__(self, n_dimensions=5, seed=None):
        super().__init__(n_dimensions, seed)
        self.qml_model = None

    def training_rows(self):
        events = sorted((d, h.name) for h in self.habits.values() for d in h.history)
        for day, name in events[-120:]:
            h = self.habits[name]
            yield day, h.features(day), int(h.history[day]), h.get_success_probability(day)

    def train_qml_model(self, seed=42):
        from quhabiton_lab import fit_vqc

        self.qml_model, comparison = fit_vqc(list(self.training_rows()), seed)
        return comparison

    def predict_future(self, days=4, start=None):
        if self.qml_model is None:
            return super().predict_future(days, start)
        inputs = [
            h.features(day) for day in self._forecast_dates(days, start) for h in self.habits.values()
        ]
        return self.qml_model.predict_proba(inputs)[:, 1].reshape(days, -1).tolist()

    def visualize_predictions(self, days=4):
        from quhabiton_lab import show_panel

        show_panel(self, "forecast", days)


def demo(seed=42, days=30):
    """Reproducible original four-habit experiment, disconnected from the database."""
    system = QuHabitonQML(seed=seed)
    for name, difficulty, frequency in [
        ("Meditation", 5, 1),
        ("Exercise", 7, 3),
        ("Reading", 3, 1),
        ("Coding", 6, 2),
    ]:
        system.add_habit(name, difficulty, frequency)
    system.entangle_habits("Meditation", "Exercise", 0.5)
    system.entangle_habits("Reading", "Coding", 0.7)
    for i in range(days):
        system.simulate_day(date(2024, 8, 5) + i * DAY)
    return system


# Only the tracker commands below write to the personal database.
def load_system(db):
    system = QuHabitonQML()
    for row in db.execute("SELECT name, difficulty, frequency FROM habits ORDER BY name"):
        system.add_habit(*row)
    for row in db.execute("SELECT first, second, strength FROM links"):
        system.entangle_habits(*row)
    for name, day, done in db.execute("SELECT name, day, done FROM checkins"):
        system.habit(name).update(bool(done), date.fromisoformat(day))
    return system


def use_tracker(args, today):
    path = args.db.expanduser()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript("""
            PRAGMA foreign_keys = ON;
            CREATE TABLE IF NOT EXISTS habits (
                name TEXT PRIMARY KEY, difficulty INTEGER NOT NULL, frequency INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS checkins (
                name TEXT REFERENCES habits(name), day TEXT, done INTEGER CHECK(done IN (0,1)),
                PRIMARY KEY(name, day)
            );
            CREATE TABLE IF NOT EXISTS links (
                first TEXT REFERENCES habits(name), second TEXT REFERENCES habits(name),
                strength REAL NOT NULL, PRIMARY KEY(first, second)
            );
        """)
        action = args.command
        db.execute("BEGIN IMMEDIATE" if action in ("add", "log", "link") else "BEGIN")
        system = load_system(db)
        if action == "add":
            habit = system.add_habit(args.name, args.difficulty, args.frequency)
            db.execute(
                "INSERT INTO habits VALUES (?,?,?)", (habit.name, habit.difficulty, habit.frequency)
            )
        elif action == "log":
            habit = system.habit(args.name)
            day = args.date or today
            if day > today:
                raise ValueError("Check-ins can only be logged for today or a past date.")
            if args.result == "clear":
                db.execute("DELETE FROM checkins WHERE name=? AND day=?", (habit.name, day.isoformat()))
                habit.history.pop(day, None)
            else:
                done = args.result == "done"
                habit.update(done, day)
                db.execute(
                    """INSERT INTO checkins VALUES (?,?,?)
                              ON CONFLICT(name, day) DO UPDATE SET done=excluded.done""",
                    (habit.name, day.isoformat(), done),
                )
        elif action == "link":
            first, second = sorted((args.first, args.second))
            system.entangle_habits(first, second, args.strength)
            if args.strength:
                db.execute("INSERT OR REPLACE INTO links VALUES (?,?,?)", (first, second, args.strength))
            else:
                db.execute("DELETE FROM links WHERE first=? AND second=?", (first, second))
    return system


def print_status(system, today):
    print(f"QuHabiton  /  {today}  /  last 7 days ending today")
    if not system.habits:
        print("No habits yet. Run python quhabiton.py add Exercise --frequency 3")
        return
    for h in system.habits.values():
        week = [h.history.get(today - i * DAY) for i in reversed(range(7))]
        result = {True: "done", False: "missed", None: "unlogged"}[week[-1]]
        rate = (
            f"{sum(h.history.values())}/{len(h.history)} done ({h.success_rate:.1%})"
            if h.history
            else "no check-ins"
        )
        probability = h.get_success_probability()
        print(
            f"{h.name}  |  {result}  |  {week.count(True)}/{h.frequency} weekly goal"
            f"  |  {rate}  |  {probability:.1%} estimate"
            f"  |  {h.score} points"
        )
        if h.links:
            print("  Linked to " + ", ".join(f"{peer.name} ({w:g})" for peer, w in h.links.items()))


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--db",
        type=Path,
        default=Path("~/.quhabiton/habits.sqlite3"),
        help="Personal SQLite file (default: ~/.quhabiton/habits.sqlite3)",
    )
    commands = cli.add_subparsers(dest="command")
    add = commands.add_parser("add", help="Create a habit")
    add.add_argument("name")
    add.add_argument("--difficulty", type=int, default=5, help="1–10 points per completion")
    add.add_argument("--frequency", type=int, default=7, help="Target days per week (1–7)")
    log = commands.add_parser("log", help="Check in, correct or clear a day")
    log.add_argument("name")
    log.add_argument("result", choices=["done", "missed", "clear"])
    log.add_argument("--date", type=date.fromisoformat, metavar="YYYY-MM-DD")
    link = commands.add_parser("link", help="Set a symmetric link or use 0 to remove it")
    link.add_argument("first")
    link.add_argument("second")
    link.add_argument("strength", type=float, help="Link weight from 0 to 1")
    commands.add_parser("status", help="Show progress for your saved habits")
    history = commands.add_parser("history", help="Show a habit's dated check-ins")
    history.add_argument("name")
    for name, help_text in [
        ("forecast", "Estimate outcomes from your logs"),
        ("demo", "Run the original four-habit simulation in memory"),
    ]:
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("--days", type=int, default=4, help="Forecast horizon (1–31)")
        sub.add_argument("--qml", action="store_true", help="Fit the optional five-qubit classifier")
        sub.add_argument("--plot", type=Path, metavar="FILE.png", help="Save a visual report")
        if name == "demo":
            sub.add_argument("--seed", type=int, default=42)
    return cli


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    if not args.command:
        args = cli.parse_args(["demo"])
    try:
        if args.command == "demo":
            system = demo(args.seed)
            today = system._next_day() - DAY
            print(f"Demo  /  30 synthetic days  /  seed {args.seed}  /  no data saved")
            print_status(system, today)
        else:
            today = date.today()
            system = use_tracker(args, today)
            if args.command == "history":
                habit = system.habit(args.name)
                if not habit.history:
                    print(f"No check-ins for {habit.name}.")
                for day, done in sorted(habit.history.items()):
                    print(day, "done" if done else "missed")
                return
            if args.command != "forecast":
                if args.command == "log":
                    print(args.date or today, args.name, args.result)
                print_status(system, today)
                return

        if not 1 <= args.days <= 31 or not system.habits:
            raise ValueError("Forecasts need a habit and a horizon of 1 to 31 days.")
        if args.plot:
            if args.plot.suffix.lower() != ".png":
                raise ValueError("Use a .png extension for the report.")
            if args.plot.exists() and not args.plot.is_file():
                raise ValueError("Choose a PNG file.")
            if (
                args.plot.exists()
                and args.command == "forecast"
                and args.plot.samefile(args.db.expanduser())
            ):
                raise ValueError("Choose a report path separate from your database.")
        if args.qml:
            n, baseline, vqc = system.train_qml_model()
            print(
                f"Last {n} held-out check-ins  /  Brier score (lower is better)"
                f"  /  baseline {baseline:.4f}  /  VQC {vqc:.4f}"
            )
        first = today + DAY
        predictions = system.predict_future(args.days, first)
        print("VQC" if args.qml else "Baseline", " /  estimated chance of success if logged")
        for i, row in enumerate(predictions):
            print(first + i * DAY, "  ".join(f"{name} {p:.1%}" for name, p in zip(system.habits, row)))
        if args.plot:
            from quhabiton_lab import plot_report

            plot_report(system, args.plot, first, predictions, synthetic=args.command == "demo")
            print("Report saved to", args.plot)
        if args.command == "demo":
            print("Start tracking with python quhabiton.py add Exercise --frequency 3")
    except ImportError as error:
        cli.error(f"{error}. For optional experiments run python -m pip install -r requirements-lab.txt")
    except (ValueError, OSError, sqlite3.Error) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
