# QuHabiton

<p align="center">
  <img src="logo.jpg" alt="QuHabiton logo" width="224" />
</p>
<p align="center"><strong>Helping your atomic habits with subatomic math</strong></p>

QuHabiton is a local habit tracker with a quantum experiment attached. Record a workout, correct yesterday's entry, or explore whether a five-qubit classifier can beat a simple estimate. The tracker runs offline with Python and SQLite.

## Try it

Use Python 3.10 or newer with SQLite. The tracker and the demo have no third-party dependencies.

```bash
git clone https://github.com/sethuiyer/QuHabiton.git
cd QuHabiton
python quhabiton.py
```

This runs a repeatable, 30-day simulation of meditation, exercise, reading and coding. It runs entirely in memory. Try `python quhabiton.py demo --seed 41` for another run.

## Track a real habit

```bash
python quhabiton.py add Exercise --difficulty 7 --frequency 3
python quhabiton.py log Exercise done
python quhabiton.py status
python quhabiton.py history Exercise
python quhabiton.py forecast --days 4
```

- Use `done` for a completion and `missed` for a missed attempt. Leave rest days blank. Missing entries contribute no evidence.
- Each habit has one entry per local calendar date. Logging again replaces that entry. `python quhabiton.py log Exercise clear` removes today's entry. Add `--date YYYY-MM-DD` to any log command to edit a past day.
- Frequency sets a target of 1–7 completions in the last seven days. Difficulty awards 1–10 points per completion. Corrections recalculate points. Forecasts never award points or change check-ins.
- The tracker saves data at `~/.quhabiton/habits.sqlite3`. To choose another file, put `--db PATH` before the command. Your database and exported charts can contain personal information. Keep them private.
- Run `python quhabiton.py --help` for all commands. Habit names are case-sensitive. Quote names with spaces.

## Where the quantum part comes in

### Two possible outcomes

The original model normalized a single complex amplitude and measured its squared magnitude. That made success certain, even after 30 missed workouts. QuHabiton now uses separate amplitudes for a miss and a completion.

$$
|\psi\rangle = \sqrt{1-p}\,|\text{miss}\rangle + \sqrt{p}\,|\text{done}\rangle
$$

For an unlinked habit, the estimate in `status` uses the last 30 check-ins. It starts at 50% and uses `(completions + 1) / (attempts + 2)`. The displayed completion rate counts all recorded attempts.

| Check-ins | Observed completion rate | Smoothed estimate |
| --- | ---: | ---: |
| None | — | 50% |
| 30 misses | 0% | 3.125% |
| 15 of each | 50% | 50% |
| 30 completions | 100% | 96.875% |

The baseline forecast estimates success **if you attempt and log the habit**. For each future weekday it combines matching weekday results with four observations' worth of weight on the overall estimate. Each date uses the same recorded history. These are experimental heuristics, with no claim of predictive accuracy on real users.

### Link habits

```bash
python quhabiton.py add Meditation
python quhabiton.py link Meditation Exercise 0.5
```

A link uses the other habit's recent results to adjust both estimates. A peer above 50% nudges the estimate up and one below 50% nudges it down. Even several links together can move it by at most 12.5 percentage points. Choose a strength from 0 to 1. Zero removes the link. These are user-chosen statistical associations. “Entanglement” is a metaphor here.

### Optional lab

The following commands use a virtual environment on macOS or Linux. The full lab was tested with Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lab.txt
python quhabiton.py demo --plot demo.png
python quhabiton.py demo --qml
```

Run `python quhabiton.py forecast --plot report.png` to render your own report. Add `--qml` to use the variational quantum classifier (VQC).

![Synthetic demo with probability forecasts, links, a habit map, Bloch states and persistence intervals](docs/demo.png)

The graph uses the original spin and charge formulas for node size and color. The habit map uses classical multidimensional scaling on standardized difficulty, weekly target, completion rate, points and estimated probability. Ripser measures finite component and loop lifetimes in the embedding. The semicircle shows the real-amplitude slice of the Bloch sphere. The geometry is exploratory and has no effect on earned points.

### Can the quantum classifier beat the baseline?

The optional VQC runs on a local Qiskit simulator with a ZZ feature map, trainable rotations, COBYLA and 512 shots. Each row uses difficulty, weekly target, recent rate, weekday estimate and linked-habit signal from **before** the check-in date. The label is the recorded outcome. Current link settings apply throughout the analysis.

Training uses up to 120 recent check-ins across habits. It requires at least 12 observations over five or more dates and both outcomes in the training portion. The last fifth of dates is held out. Each held-out date uses only earlier check-ins for its features. The classifier then refits on the full window to forecast future dates.

Here is one run of `python quhabiton.py demo --qml` with seed 42, Qiskit 2.6.3 and Qiskit Machine Learning 0.9.1. The Brier score is the mean squared error of a probability against the observed zero or one. Lower is better.

| Model | Brier score on 24 held-out synthetic check-ins |
| --- | ---: |
| Baseline | 0.1255 |
| Five-qubit VQC | 0.2213 |

The baseline won this round. It also generated the synthetic observations, so this run only demonstrates the comparison pipeline. Results may vary with simulator and optimizer versions.

## Tests

```bash
python -m unittest discover -v
```

The core tests run with the standard library. Installing the lab dependencies enables the plot and real VQC training tests.

Licensed under [Apache 2.0](LICENSE). Side effects may include quantum entanglement with parallel universe versions of yourself.
