from itertools import product

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from .baseline import load_cohort
from config import FEATURES_A, N_FOLDS, RAW_CSV, RESULTS, SEED, TARGET


CATEGORIES = [
    "VClass", "drive", "trany", "fuelType1",
    "tCharger", "sCharger", "startStop",
]
DEPTHS = [3, 5, 8, 12]
MIN_LEAVES = [10, 25, 50]


def load_training_data():
    cohort = load_cohort()

    splits = pd.read_csv(
        RESULTS / "split_assignments.csv",
        dtype={"id": str},
    ).set_index("id", verify_integrity=True)

    if not splits.index.sort_values().equals(cohort.index.sort_values()):
        raise ValueError("Vehicle IDs differ from the saved split.")

    if not splits["partition"].isin(["train", "test"]).all():
        raise ValueError("Invalid partition labels.")

    folds = splits.loc[
        splits["partition"].eq("train"), "validation_fold"
    ]
    if (
        not folds.isin(range(1, N_FOLDS + 1)).all()
        or folds.nunique() != N_FOLDS
    ):
        raise ValueError("Invalid training fold assignments.")

    extra = pd.read_csv(
        RAW_CSV,
        usecols=["id", "year", *CATEGORIES],
        dtype=str,
        keep_default_na=False,
    ).set_index("id", verify_integrity=True)

    train = cohort.loc[folds.index, [*FEATURES_A, TARGET]].join(
        extra.loc[folds.index],
        validate="one_to_one",
    )

    year = train["year"].str.strip()
    train["year"] = pd.to_numeric(year.mask(year.isin(["", "NA"])))

    for column in CATEGORIES:
        train[column] = train[column].str.strip().replace(
            {"": "Not reported", "NA": "Not reported"}
        )

    return train, folds


def build_model(numeric, categorical, depth, min_leaf):
    transforms = [
        (
            "numeric",
            make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
            ),
            numeric,
        )
    ]
    if categorical:
        transforms.append(
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical,
            )
        )

    return make_pipeline(
        ColumnTransformer(transforms, sparse_threshold=1.0),
        DecisionTreeRegressor(
            max_depth=depth,
            min_samples_leaf=min_leaf,
            random_state=SEED,
        ),
    )


def main():
    train, folds = load_training_data()
    feature_sets = [
        ("A", FEATURES_A, []),
        ("B", [*FEATURES_A, "year"], CATEGORIES),
    ]
    records = []

    for name, numeric, categorical in feature_sets:
        features = numeric + categorical

        for depth, min_leaf in product(DEPTHS, MIN_LEAVES):
            for fold in range(1, N_FOLDS + 1):
                fit = train.loc[folds.ne(fold)]
                validation = train.loc[folds.eq(fold)]

                model = build_model(
                    numeric, categorical, depth, min_leaf
                )
                model.fit(fit[features], fit[TARGET])

                train_prediction = model.predict(fit[features])
                validation_prediction = model.predict(validation[features])

                records.append({
                    "feature_set": name,
                    "max_depth": depth,
                    "min_samples_leaf": min_leaf,
                    "fold": fold,
                    "fit_rows": len(fit),
                    "validation_rows": len(validation),
                    "train_mae": mean_absolute_error(
                        fit[TARGET], train_prediction
                    ),
                    "train_rmse": root_mean_squared_error(
                        fit[TARGET], train_prediction
                    ),
                    "validation_mae": mean_absolute_error(
                        validation[TARGET], validation_prediction
                    ),
                    "validation_rmse": root_mean_squared_error(
                        validation[TARGET], validation_prediction
                    ),
                })

            print(
                f"Completed Set {name}, depth={depth}, "
                f"min_samples_leaf={min_leaf}",
                flush=True,
            )

    scores = pd.DataFrame(records)
    keys = ["feature_set", "max_depth", "min_samples_leaf"]
    metrics = [
        "train_mae", "train_rmse",
        "validation_mae", "validation_rmse",
    ]

    grouped = scores.groupby(keys)[metrics]
    means = grouped.mean().add_suffix("_mean")
    deviations = grouped.std(ddof=0).add_suffix("_sd")
    summary = means.join(deviations).reset_index()

    # select by validation MAE 
    # exact ties favor shallower trees, followed by larger minimum leaf sizes.
    best = (
        summary.sort_values(
            [
                "feature_set", "validation_mae_mean",
                "max_depth", "min_samples_leaf",
            ],
            ascending=[True, True, True, False],
        )
        .groupby("feature_set", sort=False)
        .head(1)
        .reset_index(drop=True)
    )

    scores.to_csv(RESULTS / "tree_cv_folds.csv", index=False)
    summary.to_csv(RESULTS / "tree_cv_summary.csv", index=False)
    best.to_csv(RESULTS / "tree_cv_best.csv", index=False)

    columns = [
        "feature_set", "max_depth", "min_samples_leaf",
        "train_mae_mean", "validation_mae_mean",
        "validation_rmse_mean",
    ]
    print("\nBest settings selected by validation MAE")
    print(best[columns].round(4).to_string(index=False))
    print(f"\nSaved {len(scores)} fold results and {len(summary)} settings.")


if __name__ == "__main__":
    main()