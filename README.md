# Forecasting Vehicle Fuel Economy Through ML

**Author:** Jake Rah

## Research question

How accurately can combined vehicle fuel economy (MPG) be predicted
from vehicle specifications, and does adding broader vehicle and
technology characteristics improve prediction compared with basic
engine specifications alone?

The approved project compares a training-mean baseline, Linear
Regression, and Decision Tree Regression using two feature sets.

## Project status — December 3, 2026

Completed: 
- Downloaded and inspected the DOE/EPA vehicle dataset. 
- Applied the approved conventional gasoline vehicle filters. 
- Checked target validity and missing or duplicate vehicle IDs. 
- Identified and handled explicit `NA` values in numerical predictors. 
- Created a reproducible 80/20 train/test split. 
- Evaluated the mean baseline using shuffled five-fold cross-validation on the training partition. 
- Saved cross-validation results and vehicle split assignments. 
- Evaluated Linear Regression on feature sets A and B using the same five folds. 
- Evaluated 24 decision tree configurations across the same five folds and selected the best setting for each feature set by mean validation MAE. 
- Saved training and validation metrics for all decision tree configurations. 
- Compared baseline, Linear Regression, and Decision Tree cross-validation results.
- Compare neural network architectures on the same feature sets and folds. 

Remaining:
- Interpret training and validation errors across tree depths. 
- Complete model selection and evaluate the selected configurations on the held-out test partition. 
- Complete model interpretation, diagnostic plots, and largest-error analysis. 
- Add a bundled sample and the `main.py` entry point, then verify execution in a clean environment. 

## Data

Source: DOE/EPA FuelEconomy.gov  
Download page: https://www.fueleconomy.gov/feg/download.shtml  
Target: `comb08`, combined MPG.

| Processing stage | Records |
|---|---:|
| Original CSV | 50,647 |
| Gasoline fuel types | 47,532 |
| Empty secondary fuel field | 45,502 |
| Empty alternative-technology field | 43,567 |
| Training partition | 34,853 |
| Held-out test partition | 8,714 |

The original CSV contains 84 columns.

The filters retain Regular, Midgrade, or Premium Gasoline in `fuelType1`,
with empty `fuelType2` and `atvType` fields after whitespace trimming.

The cohort has no target issues detected by the audit and no missing or
duplicate vehicle IDs. Subsequent numerical parsing identified two
missing `displ` values and three missing `cylinders` values encoded as
`NA`. The initial audit's blank counts count empty strings only.

Numerical missing values are imputed using training-fold medians.
Blank technology indicators are represented as `Not reported`
in the expanded feature pipeline.

Original CSV SHA-256:

```text
e840f1532db12a92a5f57228f137ee08704dd070aa201d02fc5d6d8a5ebe8b74
```

The original `vehicles.csv` is excluded from Git. Preserve this snapshot
locally. The live download may change, so a later download may produce
different counts and results.

## Preliminary baseline results

The baseline is `DummyRegressor(strategy="mean")`. Each fold predicts
the mean target of its own training subset.

The 80/20 split and shuffled five-fold cross-validation use seed 42.
Cross-validation uses only the 34,853-record training partition.
The 8,714-record held-out test partition has not been evaluated.

| Metric | CV mean (MPG) | SD across folds (MPG) |
|---|---:|---:|
| MAE | 3.8156 | 0.0247 |
| RMSE | 4.8706 | 0.0357 |

Lower values are better. Standard deviations use `ddof=0` and describe
variation across the five folds.

Saved evidence:
- [Data audit](results/full/data_audit.json)
- [Split and validation-fold assignments](results/full/split_assignments.csv)
- [Fold-level baseline results](results/full/baseline_cv_folds.csv)
- [Baseline summary](results/full/baseline_cv_summary.csv)

## Linear Regression Results

Both models used the same five validation folds in the training partition. 
Feature Set A relies on engine displacement and cylinder count.
Feature Set B, on the hand, incorporates model year, vehicle class, drivetrain, transmission, fuel grade and technology indicators.

| Model | Mean MAE (MPG) | Mean RMSE (MPG)
|---|---:|---:|
| Mean baseline | 3.8156 | 4.8706
| Linear Regression A | 2.3479 | 3.0617
| Linear Regression B | 1.5283 | 2.0878

Adding the expanded vehicle features reduced cross-validation MAE by 0.8197 MPG (about 35%)
compared with the engine-only linear model.

- Linear regression fold results (results/full/linear_cv_folds.csv)
- Linear regression comparison summary (results/full/linear_cv_summary.csv)

## Decision Tree Results

Decision Tree Regression was assessed using the identical five training validation folds. 
The search employed max_depth values of 3, 5, 8, and 12 alongside min_samples_leaf values of 10, 25, and 50.

| Feature set | Selected max_depth | Selected min_samples_leaf | Training MAE | CV MAE | CV RMSE |
|---|---:|---:|---:|---:|---:|
| A | 12 | 10 | 1.8891 | 1.8951 | 2.4921 |
| B | 12 | 10 | 1.0009 | 1.0808 | 1.4661 |

All errors are reported in MPG. Settings were chosen based on the average validation MAE. 
Decision Tree B outperformed Linear Regression B by approximately 29.3% in CV MAE reduction. 
These results stem from cross-validation model selection.

Fold results (results/full/tree_cv_folds.csv)
Search Summary (results/full/tree_cv_summary.csv)
Selected settings (results/full/tree_cv_best.csv)

## Neural Network Results 

Compared two MLP architectures on feature sets A and B using the same five validation folds as the linear regression and decision tree models. 
| Feature set | Hidden layer sizes | Mean CV MAE (MPG) | Mean CV RMSE (MPG) | 
|---|---|---:|---:| 
| A | (32,) | 2.0507 | 2.6440 | 
| A | (32, 16) | 2.0438 | 2.6601 | 
| B | (32,) | 1.1090 | 1.5051 | 
| B | (32, 16) | 1.0229 | 1.3985 | 
The two-layer MLP with feature set B had the lowest mean validation MAE. 
Its MAE was 0.0579 MPG lower than that of the best decision tree (1.0808 MPG), a reduction of about 5.4%. 
We selected this MLP for held-out evaluation based on mean validation MAE. 
The single-layer MLP on feature set A reached the 300-epoch limit in folds 3 and 5. 
Both scores are included in the table.

## Run the current baseline, linear regression and decision tree

Tested on macOS with Python 3.12.4, NumPy 2.2.6, SciPy 1.15.3,
pandas 2.2.3, and scikit-learn 1.6.1.

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Place the original `vehicles.csv` in the repository root, then run:

```bash
python -m src.examine --input vehicles.csv --expected-sha256 e840f1532db12a92a5f57228f137ee08704dd070aa201d02fc5d6d8a5ebe8b74
python -m src.baseline
python -m src.linear_cv
python -m src.tree_cv
python -m src.mlp
```

The audit writes `results/full/data_audit.json`.
The baseline writes the split assignments, fold metrics, and summary
listed above. Re-running replaces these generated files.

The current baseline requires the full CSV locally. The offline bundled
sample and required `python main.py` interface are planned next.

## Planned comparisons

- Feature Set A: `displ`, `cylinders`.
- Feature Set B: Set A plus `year`, `VClass`, `drive`, `trany`,
  `fuelType1`, `tCharger`, `sCharger`, and `startStop`.
- Models: mean baseline, Linear Regression, Decision Tree Regression and MLP regression
- Tree grid: `max_depth` in [3, 5, 8, 12] and
  `min_samples_leaf` in [10, 25, 50].
- Selection metric: training cross-validation MAE, with RMSE also reported.

Identifiers and fuel-economy-derived variables are excluded from model
inputs. Final comparisons will use consistent partitions. Interpretation
will describe predictive associations and the limits of random-split
generalization.

## AI assistance

ChatGPT debugging the `NA` parsing issue, interpreting execution output, and
drafting documentation.

The final report will update this disclosure to reflect the completed work.