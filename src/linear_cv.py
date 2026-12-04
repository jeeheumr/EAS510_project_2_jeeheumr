import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .baseline import load_cohort
from config import FEATURES_A, N_FOLDS, RAW_CSV, RESULTS, TARGET


def main():
    # original data check and saved training fold
    cohort = load_cohort()
    splits = pd.read_csv(RESULTS / "split_assignments.csv", dtype={"id": str})
    splits = splits.set_index("id", verify_integrity=True)
    if not splits.index.sort_values().equals(cohort.index.sort_values()):
        raise ValueError("Vehicle IDs differ from the original split.")

    folds = splits.loc[splits["partition"].eq("train"), "validation_fold"]
    if not folds.isin(range(1, N_FOLDS + 1)).all() or folds.nunique() != N_FOLDS:
        raise ValueError("Invalid training fold assignments.")

    # add expand features, matching records by vehicle ID.
    categories = [
        "VClass", "drive", "trany", "fuelType1",
        "tCharger", "sCharger", "startStop",
    ]
    
    extra = pd.read_csv(
        RAW_CSV, usecols=["id", "year", *categories],
        dtype=str, keep_default_na=False,
    ).set_index("id")

    train = cohort.loc[folds.index, [*FEATURES_A, TARGET]].join(
        extra.loc[folds.index], validate="one_to_one"
    )
    year = train["year"].str.strip()
    train["year"] = pd.to_numeric(year.mask(year.isin(["", "NA"])))
    for col in categories:
        train[col] = train[col].str.strip().replace(
            {"": "Not reported", "NA": "Not reported"}
        )

    feature_sets = [
        ("Linear A", FEATURES_A, []),
        ("Linear B", [*FEATURES_A, "year"], categories),
    ]
    records = []
    for label, numeric, categorical in feature_sets:
        transforms = [
            ("numeric", make_pipeline(
                SimpleImputer(strategy="median"), StandardScaler()
            ), numeric)
        ]
        if categorical:
            transforms.append((
                "categorical", OneHotEncoder(handle_unknown="ignore"), categorical
            ))
        model = make_pipeline(
            ColumnTransformer(transforms, sparse_threshold=1.0),
            LinearRegression(),
        )
        features = numeric + categorical

        for fold in range(1, N_FOLDS + 1):
            fit = train.loc[folds.ne(fold)]
            val = train.loc[folds.eq(fold)]
            model.fit(fit[features], fit[TARGET])
            pred = model.predict(val[features])
            records.append({
                "model": label,
                "fold": fold,
                "fit_rows": len(fit),
                "validation_rows": len(val),
                "mae_mpg": mean_absolute_error(val[TARGET], pred),
                "rmse_mpg": root_mean_squared_error(val[TARGET], pred),
            })

    scores = pd.DataFrame(records)
    baseline = pd.read_csv(RESULTS / "baseline_cv_folds.csv")
    baseline["model"] = "Mean baseline"
    combined = pd.concat([baseline, scores], ignore_index=True)
    summary = combined.groupby("model", sort=False).agg(
        mae_mean=("mae_mpg", "mean"),
        mae_sd=("mae_mpg", lambda s: s.std(ddof=0)),
        rmse_mean=("rmse_mpg", "mean"),
        rmse_sd=("rmse_mpg", lambda s: s.std(ddof=0)),
    )

    scores.to_csv(RESULTS / "linear_cv_folds.csv", index=False)
    summary.to_csv(RESULTS / "linear_cv_summary.csv")
    print(summary.round(4).to_string())
    gain = summary.loc["Linear A", "mae_mean"] - summary.loc["Linear B", "mae_mean"]
    print(f"MAE(A) - MAE(B): {gain:.4f} MPG")


if __name__ == "__main__":
    main()