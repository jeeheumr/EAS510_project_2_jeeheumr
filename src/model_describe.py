import pandas as pd
from config import FEATURES_A, RESULTS, TARGET
from .final import final_models
from .tree_cv import load_training_data

def main():
    train, _ = load_training_data()
    numeric = [*FEATURES_A, "year"]

    for name, features, pipeline in final_models():
        if name not in {"Linear B", "Tree B"}:
            continue

        pipeline.fit(train[features], train[TARGET])
        preprocessor = pipeline.steps[0][1]
        estimator = pipeline.steps[-1][1]
        scaler = preprocessor.named_transformers_["numeric"].steps[-1][1]

        if name == "Linear B":
            # convert coefficients from standardized units to original units.
            scaled = estimator.coef_[:len(numeric)]

            result = pd.DataFrame({
                "feature": numeric,
                "training_sd": scaler.scale_,
                "mpg_per_sd": scaled,
                "mpg_per_original_unit": scaled / scaler.scale_,
            })
            path = RESULTS / "linear_b_numeric_coefficients.csv"

        else:
            tree = estimator.tree_
            feature_names = preprocessor.get_feature_names_out()
            nodes = [
                ("root", 0),
                ("left", tree.children_left[0]),
                ("right", tree.children_right[0]),
            ]

            rows = []

            for branch, node in nodes:
                feature = tree.feature[node]
                if feature < 0:
                    continue

                threshold = tree.threshold[node]

                if feature < len(numeric):
                    threshold = (
                        threshold * scaler.scale_[feature] + scaler.mean_[feature]
                    )
                rows.append({
                    "branch": branch,
                    "feature": feature_names[feature],
                    "threshold_original_units": threshold,
                    "training_rows": tree.n_node_samples[node],
                })

                result = pd.DataFrame(rows)
                path = RESULTS / "tree_b_top_splits.csv"
        result.to_csv(path, index=False)
        print(result.round(4).to_string(index=False))
        print(f"Saved {path}")

if __name__ == "__main__":
    main()
