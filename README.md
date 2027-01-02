# Late signals

nanoTabPFN, trained on a new prior for time series.

## Why change the prior?

TabPFN never sees real data during training. It learns from synthetic tables, drawn from a **prior**. What the prior leaves out, the model never learns.

In the [official nanoTabPFN prior](https://docs.priorlabs.ai/cookbook/pretrain_nanotabpfn), every column is random and independent. In a time series, each column is a moment, and close moments look alike. The same event can also come a little early or late.

## What I changed

Only the prior. The model (0.64M parameters), the number of steps and the number of tables stay the same.

| Model | Training data |
|---|---|
| `official` | The official prior: independent columns |
| `gp` | Smooth curves from a Gaussian process, one typical curve per class |
| `gp_shift` | The same curves, each moved up to 30% early or late |

## Results

Mean accuracy on 16 real time series datasets (UCR), 3 seeds per model:

| `official` | `gp` | `gp_shift` |
|---|---|---|
| 75.5% | 80.8% | **85.4%** |

`gp_shift` beats the official prior on 15 of the 16 datasets (p = 0.0002). It stays ahead when I delay the real signals on purpose:

![Accuracy as the real signals are delayed](results.png)

## Why does it work?

**The shift matters, not just the difficulty.** Shifted curves are harder to classify. To check that this is not the whole story, I trained `gp_hard`: no shift, but two classes that look more alike, so the task is equally hard. It reaches only 79.1%.

**The model learns to separate harder shapes.** With shifts, one class can take many forms, and a simple boundary is no longer enough. Below, both models see the same points:

![Same points, two priors](boundaries.png)

On synthetic tasks like this one (XOR of two curves), `gp` scores 54% and `gp_shift` 89%. When a nearly straight boundary is enough, they score the same (92%).

**It does not use the order of time.** If I shuffle the time points, the same way in every row, accuracy changes by 0.3 points at most. I did not expect that.

## Limits

- Simple methods are close: 1-NN reaches 83.2%, a random forest 82.9% and logistic regression 82.5%. The lead of `gp_shift` over them is not statistically significant.
- Smooth curves alone are not the key. My own random tables with related columns (`tabular`) score 81.5%, about the same as `gp`.
- I expected the gain from shifts to grow as signals get later. Accuracy does not clearly show it.
- The GP curves are rescaled row by row, like the real series. The official tables are not, which may explain part of that gap.
- On ordinary tables there is no clear gain: `gp_shift` beats `official` on one task out of three.
- Tests cover two classes, 32 time points and at most 100 training rows. P-values are not corrected for multiple tests.

## Reproduce

| Step | File | Where | Time |
|---|---|---|---|
| 1. Train and evaluate | `late_signals.ipynb` | Kaggle, GPU T4 x2, Internet on | 54 min |
| 2. Train `gp_hard` | `control_hard_gp.py` | Kaggle, add the output of step 1 | 20 min |
| 3. Train `official` | `official_baselines.py` | Kaggle, add the outputs of steps 1 and 2 | 28 min |
| 4. Draw the boundaries | `boundaries.py` | Laptop, no GPU | 7 min |

For a quick try, set `SEEDS = [0]` in the notebook.

## Use the weights

```python
from boundaries import load, predict

model = load('gp_shift', seed=0)
proba = predict(model, x_train, y_train, x_test)
```

One series per row, 32 points at most, labels 0 or 1. All 24 trained models are in `weights/`, and every score is in the CSV files.

## Credits

- Model and training loop: [Prior Labs cookbook](https://docs.priorlabs.ai/cookbook/pretrain_nanotabpfn_teaching) and [nanoTabPFN](https://github.com/automl/nanoTabPFN)
- GP curves inspired by [CauKer](https://arxiv.org/abs/2508.02879)
- Related work: [TimEE](https://arxiv.org/abs/2607.07500), [A Causal DAG Prior](https://arxiv.org/abs/2606.21776)
- Data: [UCR archive](https://www.timeseriesclassification.com)
