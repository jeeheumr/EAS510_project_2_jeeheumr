# Forecasting Vehicle Fuel Economy Through ML

**Author:** Jake Rah

## Research question

How accurately can combined vehicle fuel economy (MPG) be predicted
from vehicle specifications, and does adding broader vehicle and
technology characteristics improve prediction compared with basic
engine specifications alone?

The project compares a training-mean baseline with Linear Regression, Decision Tree Regression, and multilayer perceptron (MLP) regression.
Each regression method is evaluated on two feature sets.

## Project status — December 5, 2026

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
- Compared two MLP architectures, `(32,)` and `(32, 16)`, on both feature sets using the same five validation folds.
- Selected the two-layer MLP with Feature Set B by mean validation MAE, then evaluated the baseline and six fitted
  models on the fixed 8,714-record test partition.
- Generated actual-versus-predicted and residual plots for MLP B and examined the five largest absolute errors on the held-out test set.
- Add the bundled sample and verified the default run from a fresh clone

Remaining:
- Analyze training and validation errors across tree depths.
- Interpret the linear regression coefficients and the selected tree's main splits.
- Complete `report.md`, including limitations, contributions, and AI assistance.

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

### Feature sets
- **Feature Set A (engine only)** used engine displacement (`displ`) and
    cylinder count (`cylinders`).
- **Feature Set B (expanded)** added model year (`year`), vehicle class (`VClass`),
    drivetrain (`drive`), transmission (`trany`), fuel grade (`fuelType1`), and
    the technology indicators `tCharger`, `sCharger`, and `startStop`.

Vehicle identifiers and fuel-economy-derived variables were excluded from the model inputs.
All models used the same saved train/test partition.

## Baseline cross-validation results

The baseline is `DummyRegressor(strategy="mean")`. Each fold predicts
the mean target of its own training subset.

The 80/20 split and shuffled five-fold cross-validation used seed 42.
Cross-validation used only the 34,853 training records.
The remaining 8,714 records were reserved until model selection was complete
and were then used for the final held-out evaluation.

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
Feature Set B adds model year, vehicle class, drivetrain, transmission, fuel grade, and technology indicators.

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

## Neural network cross-validation results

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
Both folds were included in the reported five-fold averages.

## Final held-out test results

Model selection used mean five-fold validation MAE on the training partition.
After the configurations were fixed, each model was fitted on the training partition and evaluated on the same 8,714 test vehicles.
Lower values are better for both metrics.

| Model | Feature set | Test MAE (MPG) | Test RMSE (MPG) |
|---|---|---:|---:|
| Training-mean baseline | — | 3.8085 | 4.8565 |
| Linear Regression | A | 2.3306 | 3.0331 |
| Linear Regression | B | 1.5039 | 2.0404 |
| Decision Tree | A | 1.8603 | 2.4472 |
| Decision Tree | B | 1.0410 | 1.4175 |
| MLP (32, 16) | A | 2.0173 | 2.6226 |
| MLP (32, 16) | B | **0.9886** | **1.3397** |

Feature Set B reduced test MAE for every regression method. The reduction was 0.8267 MPG for Linear Regression,
0.8193 MPG for the Decision Tree, and 1.0287 MPG for the MLP. The MLP selected by cross-validation also had the
lowest test MAE, 74.0% below the training-mean baseline.

- [Held-out metrics for all models](results/full/heldout_metrics.csv)
- [MLP B predictions and residuals](results/full/heldout_mlp_b_predictions.csv)
- [Five largest absolute errors for MLP B](results/full/heldout_mlp_b_top5.csv)

The random split measures performance on vehicles drawn from the same dataset.
Performance on future model years or previously unseen model families would require a separate evaluation.

## Run the bundled sample

From the repository root, create and activate a Python 3.12 environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```
The [bundled sample](data/sample/vehicles_sample.csv) contains 1,600 training records and 400 test records sampled separately from the original partitions with seed 42. After dependency installation, the sample runs offline without the original `vehicles.csv`.

The command fits and evaluates all seven model configurations and saves their [sample metrics](results/sample/metrics.csv). Expected results include a baseline MAE of 3.7142 MPG and an MLP B MAE of 1.3704 MPG (RMSE 1.8206 MPG).

A fresh-clone Linux CPU run with Python 3.12.16 and scikit-learn 1.6.1 took about 2.9 seconds and used about 152 MiB of peak memory. All seven models matched the macOS sample results within 0.0001 MPG for both metrics.

## Run the full-data experiments

Use the same activated environment. Place the original `vehicles.csv` in the repository root alongside `main.py`. The Data section above lists the download source and SHA-256 checksum for the project snapshot.

```bash
python main.py --full
```

This command checks the CSV checksum, audits the data, runs the baseline and cross-validation comparisons, evaluates the fixed models on the held-out test set, and generates the diagnostic plots. It writes results to `results/full/`, including the [held-out metrics](results/full/heldout_metrics.csv). Re-running the command replaces the generated full-data outputs.

The full experiments were tested on macOS with Python 3.12.4, NumPy 2.2.6, SciPy 1.15.3, pandas 2.2.3, and scikit-learn 1.6.1.

## Contributions and AI Assistance

I ran the experiments locally on the DOE/EPA vehicle dataset and checked the data audit and train/test split counts. After reorganizing the code, I verified that the linear regression results matched the previously saved results. I also generated both diagnostic figures with Matplotlib using the saved predictions for the 8,714 held-out vehicle records. I used OpenAI’s ChatGPT to help write and debug code for preprocessing, held-out evaluation, plotting, and the bundled sample run. For example, it helped me resolve an error when reading `NA` values in numeric columns. I also used ChatGPT to discuss the results, check calculations and references, and draft and revise the README and final report. [Read the final report](report.md)
