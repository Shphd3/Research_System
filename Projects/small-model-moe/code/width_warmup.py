"""CPU checks for one repeated Ax=y pair and one-step share/split transfer."""
import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


GD_LR = 0.25
ADAMW_LR = 0.002
WEIGHT_DECAY = 0.01
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8


def trajectory(width, support, optimizer, steps):
    """Return Ax on the two possibly nonzero output rows of the square system."""
    x = np.zeros(width)
    x[:support] = 1 / np.sqrt(support)
    target = np.array([1., 0.])
    weights = np.outer([0., 1.], x)  # A0 x = e2; all omitted rows stay zero.
    first = np.zeros_like(weights)
    second = np.zeros_like(weights)
    predictions = [weights @ x]
    for t in range(1, steps + 1):
        grad = np.outer(predictions[-1] - target, x)
        if optimizer == "GD":
            weights -= GD_LR * grad
        elif optimizer == "AdamW":
            first = BETA1 * first + (1 - BETA1) * grad
            second = BETA2 * second + (1 - BETA2) * grad**2
            direction = (first / (1 - BETA1**t)) / (np.sqrt(second / (1 - BETA2**t)) + EPS)
            weights *= 1 - ADAMW_LR * WEIGHT_DECAY
            weights -= ADAMW_LR * direction
        else:
            raise ValueError(f"Unknown optimizer {optimizer}")
        predictions.append(weights @ x)
    return np.array(predictions)


def transfer_case(label, target_b):
    """Compare actual one-step risks with the bidirectional transfer identity."""
    targets = np.array([1., target_b])
    sampling = np.array([0.9, 0.1])  # Training proportions of a and b.
    evaluation = np.array([0.5, 0.5])
    initial_loss = 0.5 * targets**2  # Both parameters start at zero.
    transfers = []
    risk_gap = 0.
    for i in range(2):
        step = 0.1 * np.sign(targets[i])
        shared_loss = 0.5 * (step - targets)**2
        split_parameters = np.zeros(2)
        split_parameters[i] = step
        split_loss = 0.5 * (split_parameters - targets)**2
        j = 1 - i
        transfers.append(initial_loss[j] - shared_loss[j])
        risk_gap += sampling[i] * (evaluation @ (split_loss - shared_loss))
    predicted = sampling[0] * evaluation[1] * transfers[0] + sampling[1] * evaluation[0] * transfers[1]
    np.testing.assert_allclose(risk_gap, predicted, atol=1e-14)
    return dict(case=label, target_b=target_b, a_to_b=transfers[0], b_to_a=transfers[1],
                split_minus_share=risk_gap, predicted=predicted)


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def draw(curves, output):
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.7), constrained_layout=True)
    target = np.array([1., 0.])
    for width, marker, color in [(1_000, "o", "#186676"), (10_000, "x", "#ab5035")]:
        trace = curves["GD", width, "spread"]
        error = np.linalg.norm(trace - target, axis=1) / np.sqrt(2)
        left.semilogy(error, color=color, marker=marker, markevery=(0 if width == 1000 else 2, 4),
                      markersize=5, linewidth=2 if width == 1000 else 1, label=f"d = {width:,}")
        right.plot(curves["AdamW", width, "spread"][:, 0], color=color, label=f"spread, d = {width:,}")
    right.plot(curves["AdamW", 1000, "padded"][:, 0], color="#4a4855", linestyle="--",
               label="one coordinate, both widths")
    left.axhline(0.01, color="0.5", linestyle=":", linewidth=1)
    right.axhline(1, color="0.5", linestyle=":", linewidth=1)
    left.set(title="GD on one repeated pair", ylabel="Relative residual (log scale)")
    right.set(title="AdamW on the same unit-norm signal", ylabel="Output along target (target = 1)")
    for ax in (left, right):
        ax.set_xlabel("Presentations of the same pair")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    curves, rows = {}, []
    steps = 40
    for optimizer in ("GD", "AdamW"):
        for width in (1_000, 10_000):
            for layout, support in (("padded", 1), ("spread", width)):
                trace = trajectory(width, support, optimizer, steps)
                curves[optimizer, width, layout] = trace
                residual = np.linalg.norm(trace - [1., 0.], axis=1) / np.sqrt(2)
                if optimizer == "GD":
                    np.testing.assert_allclose(residual, (1 - GD_LR)**np.arange(steps + 1), atol=1e-13)
                for t, (z, error) in enumerate(zip(trace, residual)):
                    rows.append(dict(optimizer=optimizer, width=width, layout=layout, step=t,
                                     target_output=z[0], orthogonal_output=z[1],
                                     relative_residual=error, cosine=z[0] / np.linalg.norm(z)))
    for optimizer in ("GD", "AdamW"):
        np.testing.assert_allclose(curves[optimizer, 1000, "padded"], curves[optimizer, 10000, "padded"])
    write_csv(out / "curves.csv", rows)
    cases = [transfer_case(label, b) for label, b in (("aligned", 1.), ("opposed", -1.), ("weak", 0.025))]
    write_csv(out / "transfer.csv", cases)
    draw(curves, out / "width_warmup.png")


if __name__ == "__main__":
    main()
