# Learning Rate Comparison

A small Python script that demonstrates how different learning rates affect gradient descent for simple linear regression.

The script fits a line `y = a*x + b` to a tiny dataset by minimizing mean squared error, then plots the cost over iterations for several learning rates.

## Dataset

The example data is:

| x | y  |
|---|----|
| 1 | 20 |
| 2 | 40 |
| 3 | 60 |
| 4 | 80 |

## How it works

- `cost_function(a, b, x, y)` computes the mean squared error cost `J(a, b)`.
- `dj_dA(a, b, x, y)` computes the gradient with respect to `a`.
- `dj_dB(a, b, x, y)` computes the gradient with respect to `b`.
- `run_gradient_descent(...)` runs gradient descent for each learning rate from the same initial `(a, b)` point and records cost/history.
- `main()` seeds randomness, runs the experiment, and plots cost vs. iterations.

The default learning rates compared are:

```python
ALPHAS = [0.03, 0.01, 0.003, 0.001]
```

## Requirements

- Python 3.9+
- matplotlib

Install the dependency:

```bash
pip install matplotlib
```

## Usage

Run the script from the project directory:

```bash
python learning_rate.py
```

This opens a plot showing cost `J(a,b)` over iterations for each learning rate.

## Customization

You can adjust these constants in `learning_rate.py`:

- `DATA` - input `(x, y)` samples
- `ITERATIONS` - number of gradient descent iterations
- `ALPHAS` - learning rates to compare

You can also change the random seed by calling:

```python
main(seed=42)
```

Using the same seed makes the initial `(a, b)` values reproducible.

## Output

The plot includes one line per learning rate, with a legend identifying each alpha. This makes it easy to compare convergence speed and stability across learning rates.

![image_alt](https://github.com/ShadiZd/Learning-Rate-Comparison/blob/33fcda4dd4b4f773eeaf719f38d58915a237e24e/Figure_1.png)
