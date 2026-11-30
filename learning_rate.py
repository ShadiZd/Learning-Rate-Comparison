"""Compare linear-regression gradient descent across learning rates."""

import matplotlib.pyplot as plt
import random as rd


def cost_function(a, b, x, y):
    """Return the half mean squared error cost J(a, b)."""
    m = len(x)
    if m == 0:
        raise ValueError("x and y must contain at least one sample")
    cost = 0
    for i in range(m):
        y_pred = a * x[i] + b
        cost += (y_pred - y[i]) ** 2
    return cost / (2 * m)


def dj_dA(a, b, x, y):
    """Return the partial derivative of J with respect to a."""
    m = len(x)
    if m == 0:
        raise ValueError("x and y must contain at least one sample")
    total = 0
    for i in range(m):
        y_pred = a * x[i] + b
        total += (y_pred - y[i]) * x[i]
    return total / m


def dj_dB(a, b, x, y):
    """Return the partial derivative of J with respect to b."""
    m = len(x)
    if m == 0:
        raise ValueError("x and y must contain at least one sample")
    total = 0
    for i in range(m):
        y_pred = a * x[i] + b
        total += (y_pred - y[i])
    return total / m

def run_gradient_descent(x, y, alpha_list, num_iters, ab_init):
    """Run gradient descent for each learning rate from the same initial point.

    Returns a dict mapping alpha -> list of {"cost": float, "A": float, "B": float}.
    """
    if len(x) != len(y):
        raise ValueError("x and y must have the same length")

    records = {}
    for lr in alpha_list:
        a, b = ab_init
        history = []
        for _ in range(num_iters):
            da = dj_dA(a, b, x, y)
            db = dj_dB(a, b, x, y)
            a -= lr * da
            b -= lr * db
            cost = cost_function(a, b, x, y)
            history.append({"cost": cost, "A": a, "B": b})
        records[lr] = history
    return records

DATA = [(1, 20), (2, 40), (3, 60), (4, 80)]
ITERATIONS = 10
ALPHAS = [0.03, 0.01, 0.003, 0.001]

def main(seed=0):
    """Plot cost over iterations for several learning rates."""
    rd.seed(seed)
    x_vals = [x for x, _ in DATA]
    y_vals = [y for _, y in DATA]

    ab_init = (rd.uniform(-2, 2), rd.uniform(-2, 2))
    results = run_gradient_descent(x_vals, y_vals, ALPHAS, ITERATIONS, ab_init)

    for lr, history in results.items():
        final = history[-1]
        print(
            f"Alpha: {lr} | "
            f"A: {final['A']:.4f} | "
            f"B: {final['B']:.4f} | "
            f"Cost: {final['cost']:.4f}"
        )
        costs = [step["cost"] for step in history]
        iterations_range = range(1, len(costs) + 1)
        plt.plot(iterations_range, costs, marker="o", label=f"alpha={lr}")

    plt.xlabel("Iterations")
    plt.ylabel("Cost J(a,b)")
    plt.title("Cost Function vs Iterations by Learning Rate")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()