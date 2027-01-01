# Late signals: what happens when nanoTabPFN's synthetic world runs late?

TabPFN never trains on real tables. It trains on an imaginary world, the **prior**, and can only learn what that world contains. I built a world of smooth curves, where some signals arrive early or late.

**Result:** on 16 real time series datasets, this prior reaches 85.4% mean accuracy, against 75.5% for the official Prior Labs prior given the same amount and format of training data. A control shows that the late signals matter beyond making training harder. The model did not do it by learning the order of time, which surprised me.

![Accuracy of each model as real signals are shifted](results.png)

## The idea in one minute

Two identical heartbeats can start at slightly different moments. In a table where each column is one instant, the same peak then lands in different columns.

I trained the same small model (about 0.64M parameters) in different synthetic worlds:

| Model | Synthetic world it was trained in |
|---|---|
| `official` (baseline) | The random-network prior of the [Prior Labs cookbook](https://docs.priorlabs.ai/cookbook/pretrain_nanotabpfn) |
| `gp` | Smooth random curves from Gaussian processes. Each class has its own typical curve |
| `gp_shift` | Same as `gp`, but each curve arrives up to 30% early or late |
| `gp_hard` (control) | Same as `gp`, no shifts, but the two classes are closer together, so the task is as hard as `gp_shift` |
| `tabular` | My own random tables, where columns are related to each other |

**A fair comparison.** All five get the same model, 3,000 steps, 96,000 synthetic tables, 128 rows, 8 to 32 columns and 2 classes. Only the content of the tables changes.

Two extra references:
- `course_exact`: the large model of the [DeepLearning.AI notebook](https://docs.priorlabs.ai/cookbook/pretrain_nanotabpfn_teaching), with its own 2-column prior and settings. This is not an equal comparison, because it never saw more than 2 columns.
- `official_no_pos` and `tabular_no_position`: the same models without column position encoding, as in the original architecture.

## Results

### Mean accuracy on 16 UCR datasets (%)

| Maximum shift | course_exact | official | tabular | gp | gp_hard | **gp_shift** | random forest |
|---|---|---|---|---|---|---|---|
| 0% | 61.1 | 75.5 | 81.5 | 80.8 | 79.1 | **85.4** | 82.9 |
| 5% | 57.9 | 70.5 | 74.1 | 74.6 | 73.2 | **79.0** | 76.4 |
| 10% | 55.4 | 63.7 | 66.7 | 66.6 | 66.4 | **72.6** | 71.6 |
| 15% | 53.4 | 60.7 | 63.3 | 62.7 | 62.2 | **69.6** | 67.8 |
| 20% | 52.9 | 59.9 | 61.5 | 60.6 | 59.9 | **67.7** | 67.0 |
| 25% | 52.4 | 58.5 | 59.9 | 58.6 | 58.2 | **65.7** | 65.4 |

### What the tests say

Accuracy is the main metric. Tests are two-sided Wilcoxon tests over 16 datasets, after averaging 3 training seeds.

| Question | Difference | p | Answer |
|---|---|---|---|
| Does `gp_shift` beat the `official` prior? | +9.9 points, better on 15/16 | 0.0002 | Yes |
| ...and without position encoding (`official_no_pos`, 77.4%)? | +8.0 points, 12/16 | 0.004 | Yes |
| Does `gp` alone beat `official`? | +5.3 points, 14/16 | 0.002 | Yes |
| Does `gp` alone beat my `tabular` prior? (**H1**) | -0.7 points, 5/16 | 0.23 | No |
| Does `gp_shift` beat my `tabular` prior? | +3.9 points, 10/16 | 0.10 | Not shown with no added shift. Yes at 25% shift (+5.8, p = 0.0001) |
| Do shifts help on the original series (`gp_shift` vs `gp`)? | +4.6 points, 12/16 | 0.005 | Yes |
| Do shifts help beyond difficulty (`gp_shift` vs `gp_hard`)? | +6.3 points, 13/16 | 0.002 | Yes |
| Does the gain over `gp` grow as signals get later? (**H2**) | +2.5 points, 9/16 | 0.27 | Not confirmed. In AUC, p = 0.03 |
| Does `gp_shift` beat a random forest? | +2.5 points, 7/16 | 0.50 | No, they are tied |

H1 and H2 were my two starting hypotheses, and neither was confirmed on accuracy. I added the control and the official baselines after seeing the first results. In both cases, the rule for reading the result was written in the script before it ran.

![The control experiment](control.png)

## How the prior shapes what the model learns

- **Independent columns.** In the official prior, every column is drawn separately. Neighbouring instants of a real signal are strongly related, and the model never saw that. My `tabular` and `gp` worlds both have related columns, and both do better.
- **Curves always on time.** In `gp`, the two classes differ only by their average curve. A nearly straight boundary can separate them.
- **Late signals.** With shifts, one class takes many shapes. The model probably has to learn more flexible boundaries, and these also help on real data with no added shift.

These explanations fit the results, but I have not tested them directly.

**It did not learn time.** I shuffled the time points, in the same way for every row, for the `tabular`, `gp`, `gp_hard` and `gp_shift` models. Accuracy changed by 0.3 points at most. They do not rely on the order of the columns.

## Limits

- The models are small and every series is reduced to 32 points. This is not a competitor to the real TabPFN or to dedicated time series methods.
- The official prior is meant for ordinary tables, not for time series. I kept its way of generating data and changed only the format: 8 to 32 columns instead of 3, 128 rows instead of 50, and 2 classes instead of 2 or 3.
- On ordinary tables the advantage disappears. `official` scores 94.2% on breast cancer against 93.1% for `gp_shift`, and 96.1% against 94.6% on one wine task. `gp_shift` is ahead on the other, 97.8% against 96.0%.
- The results cover two-class problems only, with at most 100 training rows and 600 test rows per dataset.
- The p-values are not corrected for multiple comparisons.
- Shifts hurt on a few series. On TwoLeadECG, `gp_shift` scores 77.0% against 81.8% for `gp`.

## Run it

Everything runs on free Kaggle GPUs. Synthetic data is generated on the fly and the real datasets download automatically. Choose *GPU T4 x2* and turn Internet on.

| Step | File | Inputs to add on Kaggle | Time measured |
|---|---|---|---|
| 1. Main experiment | `late_signals.ipynb` | none | 54 min |
| 2. Control | `control_hard_gp.py` | output of step 1 | 20 min |
| 3. Official baselines | `official_baselines.py` | outputs of steps 1 and 2 | 28 min |

One model trains in about 8 minutes on a single T4. For a quick try, set `SEEDS = [0]` in the notebook.

To redraw the figures, run `python make_figure.py`.

## Use the trained weights

All 24 trained models are in [`weights/`](weights), as `<model>_seed<0|1|2>.pt`. After running the cells that define `NanoTabPFN`, `resample` and `predict`:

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
| `control_hard_gp.py`, `official_baselines.py` | Control and official baselines |
| `results_all.csv`, `results_tables_all.csv` | Every score on the real series and on the ordinary tables |
| `make_figure.py`, `make_animations.py` | Code for the figures and the two animations |
| `priors.png` | Examples from my synthetic worlds |

`tabular_no_position` was called `course` in the first run. I renamed it because it uses my own random tables, not the course prior.

## Credits

- Model and training loop adapted from the [Prior Labs teaching cookbook](https://docs.priorlabs.ai/cookbook/pretrain_nanotabpfn_teaching) and [nanoTabPFN](https://github.com/automl/nanoTabPFN).
- Official prior adapted from the Prior Labs [full pretraining cookbook](https://docs.priorlabs.ai/cookbook/pretrain_nanotabpfn).
- GP kernel mixtures inspired by [CauKer](https://arxiv.org/abs/2508.02879). I did not use its causal graph.
- Related, much larger work on synthetic priors for time series classification: [TimEE](https://arxiv.org/abs/2607.07500) and [A Causal DAG Prior](https://arxiv.org/abs/2606.21776).
- Real data: [UCR archive](https://www.timeseriesclassification.com).
