"""Optional experiments. Nothing here writes back to the habit ledger."""

from __future__ import annotations

from datetime import timedelta


def fit_vqc(rows, seed):
    """Evaluate chronologically, then refit on all available rows for forecasting."""
    dates = sorted({r[0] for r in rows})
    if len(dates) < 5 or len(rows) < 12:
        raise ValueError("VQC needs at least 12 check-ins across 5 days. Try a baseline forecast.")
    cutoff = dates[int(0.8 * len(dates))]
    split = next(i for i, r in enumerate(rows) if r[0] >= cutoff)
    if len({r[2] for r in rows[:split]}) != 2:
        raise ValueError(
            "VQC needs both done and missed in the earlier training days. "
            "Use the baseline forecast for now."
        )

    import numpy as np
    from qiskit.circuit.library import real_amplitudes, zz_feature_map
    from qiskit.primitives import StatevectorSampler
    from qiskit_machine_learning.algorithms import VQC
    from qiskit_machine_learning.optimizers import COBYLA

    x = np.asarray([r[1] for r in rows])
    y = np.asarray([r[2] for r in rows])

    def fit(count):
        circuit = real_amplitudes(5, reps=1, entanglement="linear")
        classifier = VQC(
            feature_map=zz_feature_map(5, reps=1, entanglement="linear"),
            ansatz=circuit,
            optimizer=COBYLA(maxiter=32),
            initial_point=np.random.default_rng(seed).uniform(-0.5, 0.5, circuit.num_parameters),
            sampler=StatevectorSampler(default_shots=512, seed=seed),
        )
        return classifier.fit(x[:count], y[:count])

    # Both models get the same rolling, pre-day information on the holdout.
    predicted = fit(split).predict_proba(x[split:])[:, 1]
    baseline = np.asarray([r[3] for r in rows[split:]])
    actual = y[split:]
    comparison = (
        len(actual),
        float(np.mean((baseline - actual) ** 2)),
        float(np.mean((predicted - actual) ** 2)),
    )
    return fit(len(rows)), comparison


def habit_map(system):
    """Classical metric MDS for Euclidean data via the centered feature matrix."""
    import numpy as np

    features = np.array(
        [
            [h.difficulty, h.frequency, h.success_rate, h.score, h.get_success_probability()]
            for h in system.habits.values()
        ]
    )
    if not len(features):
        raise ValueError("The map needs at least one habit.")
    std = features.std(axis=0)
    centered = (features - features.mean(axis=0)) / np.where(std > 1e-12, std, 1)
    # Reject residual roundoff in constant columns (common for identical habits).
    centered[:, std < 1e-12] = 0
    left, singular, _ = np.linalg.svd(centered, full_matrices=False)
    k = min(system.n_dimensions, len(singular))
    return left[:, :k] * singular[:k]


def intervals(points):
    """Finite lifetimes only. The surviving H0 component has no death time."""
    import numpy as np
    from ripser import ripser
    from scipy.spatial.distance import cdist

    if len(points) < 2:
        return []
    distances = cdist(points, points)
    diagrams = ripser(distances, distance_matrix=True, maxdim=1)["dgms"]
    return [
        (dimension, float(birth), float(death))
        for dimension, bars in enumerate(diagrams)
        for birth, death in bars
        if np.isfinite([birth, death]).all()
    ]


INK = "#183452"
TEAL = "#087e79"
BLUE = "#405eb3"


def _draw_panel(ax, key, system, start, predictions):
    import numpy as np

    habits = list(system.habits.values())
    names = list(system.habits)
    ax.set_frame_on(False)
    ax.tick_params(length=0, colors=INK, labelsize=9, pad=6)

    def title(text):
        ax.set_title(text, loc="left", color=INK, fontsize=13, weight="bold", pad=14)

    if key == "forecast":
        from matplotlib.colors import LinearSegmentedColormap

        model = "Five-qubit VQC" if getattr(system, "qml_model", None) else "Baseline"
        title(f"{model}   /   probability of success on a logged attempt")
        matrix = np.asarray(predictions).T
        colors = LinearSegmentedColormap.from_list("sea", ["#edf5f9", "#afdeda", "#006762"])
        ax.imshow(matrix, cmap=colors, vmin=0, vmax=1, aspect="auto")
        ax.set_yticks(range(len(names)), names)
        dates = [start + timedelta(days=i) for i in range(len(predictions))]
        ax.set_xticks(
            range(len(dates)),
            [d.strftime("%a %d %b") for d in dates],
            rotation=55 if len(dates) > 10 else 0,
        )
        for (i, j), p in np.ndenumerate(matrix):
            ax.text(
                j,
                i,
                f"{p:.0%}",
                ha="center",
                va="center",
                weight="bold",
                color="white" if p > 0.73 else INK,
                size=10,
            )
        return

    if key == "links":
        import networkx as nx

        title("Linked habits   /   chosen strengths")
        graph = nx.Graph()
        graph.add_nodes_from(names)
        graph.add_weighted_edges_from(
            (h.name, peer.name, w) for h in habits for peer, w in h.links.items()
        )
        pos = nx.circular_layout(graph)
        nx.draw_networkx_edges(
            graph,
            pos,
            ax=ax,
            edge_color="#84a8c3",
            width=[4 * w for _, _, w in graph.edges(data="weight")],
        )
        nx.draw_networkx_edge_labels(
            graph,
            pos,
            ax=ax,
            font_color=BLUE,
            rotate=False,
            edge_labels=nx.get_edge_attributes(graph, "weight"),
        )
        nx.draw_networkx_nodes(
            graph,
            pos,
            ax=ax,
            node_size=[900 * h.spin for h in habits],
            node_color=[h.charge for h in habits],
            vmin=-0.9,
            vmax=0.6,
            cmap="winter",
            edgecolors="white",
        )
        for name, xy in pos.items():
            ax.annotate(
                name,
                xy,
                xytext=(0, -16),
                textcoords="offset points",
                va="top",
                ha="center",
                color=INK,
                fontsize=10,
                bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "none"},
            )
        ax.margins(0.28)
        ax.axis("off")
        return

    if key == "bloch":
        title("Bloch sphere   /   real amplitudes")
        # For real nonnegative amplitudes x = 2ab, y = 0, z = a² - b².
        a, b = np.array([h.amplitudes() for h in habits]).T
        x, z = 2 * a * b, a**2 - b**2
        angle = np.linspace(0, np.pi, 100)
        ax.plot(np.sin(angle), np.cos(angle), color="#99bdce", lw=2)
        ax.text(-0.05, 1, "Miss", ha="right", va="center", color=INK)
        ax.text(-0.05, -1, "Done", ha="right", va="center", color=INK)
        ax.set(xlim=(-0.55, 3.35), ylim=(-1.2, 1.2), aspect="equal")
        ax.axis("off")
        ax.scatter(x, z, color=TEAL, s=60, zorder=3)
        order = np.argsort(-z)
        heights = np.linspace(0.87, -0.87, len(names)) if len(names) > 1 else [0]
        for index, height in zip(order, heights):
            ax.annotate(
                f"{names[index]}   {b[index] ** 2:.1%}",
                (x[index], z[index]),
                xytext=(1.43, height),
                va="center",
                color=INK,
                fontsize=9,
                arrowprops={"arrowstyle": "-", "color": "#99bdce", "shrinkB": 5},
            )
        return
    else:
        points = habit_map(system)
        if key == "topology":
            title("Persistence   /   finite lifetimes")
            bars = intervals(points)
            if not bars:
                ax.text(0.5, 0.5, "No finite intervals", ha="center", transform=ax.transAxes)
                ax.axis("off")
                return
            for i, (dimension, birth, death) in enumerate(bars):
                ax.hlines(i, birth, death, color=(TEAL, BLUE)[dimension], lw=5)
            ax.set_yticks(
                range(len(bars)), ["H0 · component" if d == 0 else "H1 · loop" for d, _, _ in bars]
            )
            ax.set_xlabel("Distance", color=INK)
            ax.margins(y=0.25)
            return

        title("Habit map   /   first two MDS axes")
        x = points[:, 0]
        z = points[:, 1] if points.shape[1] > 1 else np.zeros(len(points))
        ax.axhline(0, color="#dce7ed")
        ax.axvline(0, color="#dce7ed")
        ax.margins(0.36)
    ax.scatter(x, z, color=TEAL, s=80, zorder=3)
    groups = {}
    for name, u, v in zip(names, x, z):
        groups.setdefault((round(u, 8), round(v, 8)), []).append(name)
    for point, labels in groups.items():
        ax.annotate(
            "\n".join(labels),
            point,
            xytext=(9, 1),
            textcoords="offset points",
            va="center",
            color=INK,
            fontsize=9,
        )


def plot_report(system, path, start, predictions, synthetic=False):
    import matplotlib.pyplot as plt

    height = max(1.6, len(system.habits) * 0.42)
    fig = plt.figure(figsize=(max(12, len(predictions) * 0.8), height + 8), layout="constrained")
    grid = fig.add_gridspec(3, 2, height_ratios=[height, 3, 3], hspace=0.15, wspace=0.1)
    label = "Synthetic demo" if synthetic else "Habit report"
    fig.suptitle(
        f"QuHabiton    /    {label}    /    {start:%d %b %Y}", fontsize=19, weight="bold", color=INK
    )
    try:
        _draw_panel(fig.add_subplot(grid[0, :]), "forecast", system, start, predictions)
        for i, key in enumerate(("links", "map", "bloch", "topology")):
            _draw_panel(fig.add_subplot(grid[1 + i // 2, i % 2]), key, system, start, predictions)
        fig.savefig(path, dpi=140, bbox_inches="tight")
    finally:
        plt.close(fig)


def show_panel(system, key, days=4):
    import matplotlib.pyplot as plt

    if not system.habits:
        raise ValueError("Add a habit before plotting.")
    start = system._next_day()
    predictions = system.predict_future(days, start) if key == "forecast" else None
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    _draw_panel(ax, key, system, start, predictions)
    plt.show()
    return fig
