import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import FEATURES_A, N_FOLDS, RESULTS, SEED, TARGET
from .tree_cv import CATEGORIES, load_training_data


def build_model(numeric, categorical, layers):
    transforms = [
        ("numeric", make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
        ), numeric)
    ]
    if categorical:
        transforms.append((
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical,
        ))

    return make_pipeline(
        ColumnTransformer(transforms, sparse_threshold=1.0),
        MLPRegressor(
            hidden_layer_sizes=layers,
            activation="relu",
            solver="adam",
            learning_rate_init=0.001,
            max_iter=300,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=15,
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
        for layers in [(32,), (32, 16)]:
            for fold in range(1, N_FOLDS + 1):
                fit = train.loc[folds.ne(fold)]
                val = train.loc[folds.eq(fold)]

                model = build_model(numeric, categorical, layers)
                model.fit(fit[features], fit[TARGET])
                prediction = model.predict(val[features])

                mae = mean_absolute_error(val[TARGET], prediction)
                rmse = root_mean_squared_error(val[TARGET], prediction)
                epochs = model.named_steps["mlpregressor"].n_iter_

                records.append({
                    "feature_set": name,
                    "architecture": str(layers),
                    "fold": fold,
                    "epochs": epochs,
                    "validation_mae": mae,
                    "validation_rmse": rmse,
                })
                print(
                    f"Set {name} | {layers} | fold {fold}/{N_FOLDS} | "
                    f"epochs={epochs} | MAE={mae:.4f} MPG",
                    flush=True,
                )

    scores = pd.DataFrame(records)
    grouped = scores.groupby(["feature_set", "architecture"], sort=False)
    metrics = ["validation_mae", "validation_rmse"]
    summary = (
        grouped[metrics].mean().add_suffix("_mean")
        .join(grouped[metrics].std(ddof=0).add_suffix("_sd"))
        .reset_index()
        .sort_values("validation_mae_mean")
    )

    scores.to_csv(RESULTS / "mlp_cv_folds.csv", index=False)
    summary.to_csv(RESULTS / "mlp_cv_summary.csv", index=False)
    print("\nMLP results ranked by mean validation MAE (MPG)")
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()