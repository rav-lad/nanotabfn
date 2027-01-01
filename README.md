# Late signals: what happens when nanoTabPFN's synthetic world runs late?

TabPFN never trains on real tables. It trains on an imaginary world, the **prior**, and can only learn what that world contains. I changed one thing in that world: some signals now arrive early or late.

**Result:** on 16 real time series datasets, adding time shifts to the prior raised mean accuracy from 80.8% to 85.4%. A control showed this is not simply because the training task became harder. The model did not do it by learning the order of time, which surprised me.

![Accuracy of each model as real signals are shifted](results.png)

## The idea in one minute

Two identical heartbeats can start at slightly different moments. In a table where each column is one instant, the same peak then lands in different columns.

I trained the same small model (about 0.64M parameters) in different synthetic worlds:

| Model | Synthetic world it was trained in |
|---|---|
| `tabular` | Random tables from small random networks |
| `gp` | Smooth random curves from Gaussian processes. Each class has its own typical curve |
| `gp_shift` | Same as `gp`, but each curve arrives up to 30% early or late |
| `gp_hard` (control) | Same as `gp`, no shifts, but the two classes are closer together, so the task is as hard as `gp_shift` |
| `course` | Same as `tabular`, without column position encoding |

Architecture, number of steps and optimizer are identical. Only the prior changes, except for `course`, which checks the effect of position encoding.

## Hypotheses and verdicts

Accuracy is the main metric. Tests are two-sided Wilcoxon tests over 16 datasets, after averaging 3 training seeds.

| Hypothesis | Result | Verdict |
|---|---|---|
| **H1.** GP curves help on real series (`gp` vs `tabular`) | -0.7 points, p = 0.23 | Not supported |
| **H2.** Shifts help more as real signals become more misaligned (`gp_shift` vs `gp`) | The gap grows by 2.5 points, p = 0.27. In AUC, p = 0.03 | Not confirmed on the main metric |
| **Unplanned finding.** Shifts help even on the original series (`gp_shift` vs `gp`) | +4.6 points, p = 0.005 | Supported |
| **Control.** Shifts help beyond difficulty (`gp_shift` vs `gp_hard`) | +6.3 points, p = 0.002 | Supported |

I added the control after seeing the first results. Its reading rule was written in the script before it ran.

### Mean accuracy on 16 UCR datasets

| Maximum shift | tabular | gp | gp_hard | **gp_shift** | random forest |
|---|---|---|---|---|---|
| 0% | 81.5 | 80.8 | 79.1 | **85.4** | 82.9 |
| 5% | 74.1 | 74.6 | 73.2 | **79.0** | 76.4 |
| 10% | 66.7 | 66.6 | 66.4 | **72.6** | 71.6 |
| 15% | 63.3 | 62.7 | 62.2 | **69.6** | 67.8 |
| 20% | 61.5 | 60.6 | 59.9 | **67.7** | 67.0 |
| 25% | 59.9 | 58.6 | 58.2 | **65.7** | 65.4 |

`gp_shift` and the random forest are statistically tied (p = 0.50 with no shift, p = 0.56 at 25%).

## How the prior shapes what the model learns

- **Easy world, simple habits.** In `gp`, the two classes differ only by their average curve. A nearly straight boundary can separate them.
- **Late signals, richer habits.** With shifts, one class takes many shapes. The model probably has to learn more flexible boundaries, and these also help on real data with no added shift.

This explanation fits the results, but I have not tested it directly.

**It did not learn time.** Shuffling the time points, in the same way for every row, changes accuracy by 0.3 points at most for every model. None of them relies on the order of the columns.

## Limits

- The models are small and every series is reduced to 32 points. This is not a competitor to the real TabPFN or to dedicated time series methods.
- `course` uses the course architecture with my settings and my random-table prior. I did not evaluate the original 2D notebook model.
- The results cover two-class problems only, with at most 100 training rows and 600 test rows per dataset.
- The p-values are not corrected for multiple comparisons.
- There is a cost on some ordinary tables: 93.1% for `gp_shift` against 95.9% for `tabular` on breast cancer, and 94.6% against 97.0% on one of two wine tasks. On the other, they score 97.8% and 97.2%.
- Shifts also hurt on a few series. On TwoLeadECG, `gp_shift` scores 77.0% against 81.8% for `gp`.

## Run it

Everything runs on free Kaggle GPUs. Synthetic data is generated on the fly and the real datasets download automatically.

1. **Main experiment:** open `late_signals.ipynb` on Kaggle, choose *GPU T4 x2*, turn Internet on and run all cells. It trains 12 models and took **54 minutes**.
2. **Control:** create a Kaggle script from `control_hard_gp.py` with the same settings, and add the output of the first notebook as an input. It took **20 minutes**.

One model trains in about 8 minutes on a single T4. For a quick try, set `SEEDS = [0]` in the notebook.

## Use the trained weights

All 15 trained models are in [`weights/`](weights), as `<model>_seed<0|1|2>.pt`. After running the cells that define `NanoTabPFN`, `resample` and `predict`:

```python
saved = torch.load('weights/gp_shift_seed0.pt', map_location='cpu')
model = NanoTabPFN(**saved['config']).eval()
model.load_state_dict(saved['state_dict'])

# x_train, x_test: one series per row. y_train: 0 or 1
proba = predict(model, resample(x_train), y_train, resample(x_test))
```

## Files

| File | Content |
|---|---|
| `late_signals.ipynb` | Main experiment (`late_signals.py` is the same code as text, `build.py` converts it) |
| `control_hard_gp.py` | Control experiment |
| `results_with_control.csv` | Every score on the real series |
| `make_figure.py`, `make_animations.py` | Code for the figure and the two animations |
| `priors.png` | Examples from each synthetic world |

## Credits

- Model and training loop adapted from the [Prior Labs teaching cookbook](https://docs.priorlabs.ai/cookbook/pretrain_nanotabpfn_teaching) and [nanoTabPFN](https://github.com/automl/nanoTabPFN).
- GP kernel mixtures inspired by [CauKer](https://arxiv.org/abs/2508.02879). I did not use its causal graph.
- Related, much larger work on synthetic priors for time series classification: [TimEE](https://arxiv.org/abs/2607.07500) and [A Causal DAG Prior](https://arxiv.org/abs/2606.21776).
- Real data: [UCR archive](https://www.timeseriesclassification.com).
