# Tennis Racket Swingweight Prediction

This project predicts a racket's swingweight from weight, balance point, length, head size and brand, all of which you can measure or read off the racket at home. Cross-validated on our dataset of 1,253 rackets from nine brands, the model is off by about 5.3 kg·cm² on average, within roughly one point of the best these inputs allow.

## 1. The problem

Swingweight is how heavy a racket feels when you swing it. Physically it is the racket's moment of inertia about a point 10 cm from the butt end. Measuring it takes a dedicated swingweight machine, which most players and shops don't have.

The inputs are easy to get:

| Input | Unit | How you get it |
|---|---|---|
| `weight` | g | Kitchen scale |
| `balance` | cm from the butt end | Balance the racket on an edge and measure where it tips |
| `length` | in | Tape measure (26.75 to 28″ in the data) |
| `headsize` | sq in | Printed on the racket |
| `mfg` | brand | Printed on the racket |

The target is `swingweight` in kg·cm². In our dataset of 1,253 rackets from nine brands it has a mean of 317, a standard deviation of 12.7, and ranges from 265 to 362.

### The physics, and why there's a limit

The [parallel-axis theorem](https://en.wikipedia.org/wiki/Parallel_axis_theorem) splits swingweight into two parts:

```
SW  =  I_cm  +  M · (b − 10)²
       └─┬─┘    └─────┬─────┘
  how the mass is    follows directly from
  spread along the   weight (M) and balance (b)
  frame 
```

The second term can be computed exactly from weight and balance. It is the engineered feature `phys_moi = weight · (balance − 10)²`. The first term is the part the model has to approximate from the other inputs. It depends on where along the frame the mass sits: in the head, at the handle, or spread evenly. None of the five inputs measures that directly, so two rackets with the same weight, balance and length can have different swingweights, and no model can recover the difference from these inputs.

The size of that difference can be measured. In the dataset, 636 rackets share their weight (within 0.5 g), balance (within 0.05 cm) and length with at least one other racket (168 such groups). Within those groups swingweight still varies with a standard deviation of about 5.7 kg·cm², which corresponds to a mean absolute error of about 4.5. Even a perfect model could not average much better than that.

![Histogram of swingweight minus the group average for rackets with identical weight, balance and length](docs/img/identical-rackets.png)

## 2. Best point estimate

All numbers are out-of-fold MAE from 5-fold cross-validation stratified by brand (n = 1,253). Lower is better.

| Predictor | MAE (kg·cm²) |
|---|---|
| Always guess the average | 10.0 |
| Guess the brand's average | 9.8 |
| Weight only (linear) | 8.0 |
| Weight + balance (linear) | 6.0 |
| + length, `phys_moi` (linear) | 5.7 |
| + head size, brand (linear) | 5.4 |
| Best model, ensemble (nested CV) | 5.3 |
| *Limit from identical rackets* | *≈ 4.5* |

![Bar chart of cross-validated error as inputs are added, with the limit from identical rackets as a dashed line](docs/img/baseline-ladder.png)

Most of the gain comes from weight and balance: together they cut the error from 10.0 to 6.0. Brand alone barely helps, since guessing the brand's average only moves the error from 10.0 to 9.8.

A linear model with the physics features gets to 5.4, against 5.3 for the best ensemble. That gap is smaller than the fold-to-fold variation, so the simple model is the sensible choice.

The distance from 5.3 to the limit of about 4.5 is small. Closing it would take an input that measures how the mass is distributed, such as twistweight. Tuning the algorithm won't get there.

Nested-CV leaderboard (5 outer folds, hyperparameters tuned inside each fold):

| Model | MAE (mean ± std) | RMSE (mean ± std) | Within ±5 |
|---|---|---|---|
| Stacking (RidgeCV meta) | 5.28 ± 0.22 | 7.10 ± 0.31 | 59% |
| Voting ensemble (equal weights) | 5.29 ± 0.20 | 7.07 ± 0.31 | 59% |
| XGBoost (tuned) | 5.33 ± 0.19 | 7.17 ± 0.29 | 59% |
| Gradient boosting | 5.34 ± 0.24 | 7.15 ± 0.33 | 60% |
| Gaussian process (RBF) | 5.39 ± 0.15 | 7.25 ± 0.32 | 59% |
| Lasso CV | 5.43 ± 0.17 | 7.24 ± 0.30 | 57% |
| Ridge (linear) | 5.44 ± 0.17 | 7.26 ± 0.31 | 57% |

"Within ±5" is the share of predictions within 5 kg·cm² of the true value.

Out-of-fold predictions of the ridge model, and the residuals by brand:

![Predicted vs actual swingweight and residuals by brand for the ridge model](docs/img/predicted-vs-actual.png)

### Quick estimate by hand

If you want a number without running any code, this equation has eight constants, fitted on all 1,253 rackets. Cross-validated, it is as accurate as the ridge model above: MAE 5.43 ± 0.16, with 58% of predictions within 5 kg·cm².

```
swingweight = 84.3 + 0.525·T − 183·M + 0.883·ML2 − 2.8·Dunlop + 4.23·Prince + 3.65·ProKennex − 3.72·Volkl

T   = weight · (balance − 10)² / 1000     (weight in g, balance in cm)
M   = weight / 1000
ML2 = weight · length² / 1000             (length in inches)
Dunlop, Prince, ProKennex, Volkl = 1 for that brand, 0 otherwise (other brands get no offset)
```

Example: a 300 g Wilson, 27 in long, with the balance point 32 cm from the butt end. Then T = 145.2, M = 0.3 and ML2 = 218.7, so swingweight = 84.3 + 76.2 − 54.9 + 193.1 ≈ 299.

The equation is empirical: the coefficient on `T` is 0.53, where pure physics would give 1, and `M` and `ML2` are collinear, so the individual constants are not physical quantities.

The full analysis is in [`notebooks/supervised_swingweight_prediction.ipynb`](notebooks/supervised_swingweight_prediction.ipynb).

## Repository layout

```
data/                     not included, see DATA.md
notebooks/
  supervised_swingweight_prediction.ipynb   main analysis
  experiment_template.ipynb                 template for new experiments
src/tennisracketswingweightprediction/
  data/                   data preparation
  supervised_utils.py     physics features, preprocessing, model suite, tuning
  evaluation.py           out-of-fold CV engine and metrics
  tracking.py             MLflow logging
archive/                  earlier and side experiments (see archive/README.md)
```

## Quickstart

The notebook reads `data/racquet_data_refresh.csv`, which is not included in this repository (see [Data](#data)). Put a table with the columns described there in that place first.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
jupyter notebook notebooks/supervised_swingweight_prediction.ipynb
```

## Data

The analysis uses a table of 1,379 racquets collected from a public online racquet database. The table is not included here, because the database's terms of use restrict copying and automated collection of its content and we do not have permission to redistribute it. See [`DATA.md`](DATA.md) for the format the notebook expects, so you can use your own measurements or another source.

## Beyond the point estimate

The [`archive/`](archive/) folder holds work outside the main result: prediction intervals (conformal, quantile regression, Gaussian process), GANs that generate synthetic rackets, AutoML runs, and early experiments on the original 263-racket dataset.
