import pandas as pd 
from sklearn.base import clone 
from sklearn.dummy import DummyRegressor 
from sklearn.linear_model import LinearRegression 
from sklearn.metrics import mean_absolute_error, root_mean_squared_error 
from sklearn.pipeline import make_pipeline 
from config import FEATURES_A, RAW_CSV, RESULTS, TARGET 
from .baseline import load_cohort 
from .mlp import build_model as build_mlp 
from .tree_cv import CATEGORIES, build_model as build_tree 

def load_partitions(): 
    # load_cohort verifies the CSV checksum and applies the audited filters. 
    cohort = load_cohort() 
    split = pd.read_csv(
        RESULTS / "split_assignments.csv",
        dtype={"id": str},
        ) 
    partition = split.set_index("id", verify_integrity=True)["partition"]
    if not partition.index.sort_values().equals(cohort.index.sort_values()): 
        raise ValueError("Cohort and saved split contain different vehicle IDs.")
    
    expected_counts = {"train": 34853, "test": 8714} 
    
    if partition.value_counts(dropna=False).to_dict() != expected_counts: 
        raise ValueError("Unexpected partition sizes for the audited full dataset.") 
    
    extra = pd.read_csv(
        RAW_CSV, 
        usecols=["id", "year", "make", "model", *CATEGORIES], 
        dtype=str, 
        keep_default_na=False, 
    ).set_index("id", verify_integrity=True) 
    
    data = cohort.loc[partition.index, [*FEATURES_A, TARGET]].join(
        extra.loc[partition.index],
        validate="one_to_one", 
    ) 
    
    # use the same missing-value handling as the cross-validation scripts.
    year = data["year"].str.strip()
    data["year"] = pd.to_numeric(year.mask(year.isin(["", "NA"])))
    
    for column in CATEGORIES: 
        data[column] = data[column].str.strip().replace(
            {"": "Not reported", "NA": "Not reported"}
            )
    train = data.loc[partition.eq("train")]
    test = data.loc[partition.eq("test")]
    return train, test

def final_models(): 
    yield "Mean baseline", FEATURES_A, DummyRegressor(strategy="mean")
    
    feature_sets = [
        ("A", FEATURES_A, []),
        ("B", [*FEATURES_A, "year"], CATEGORIES),
    ] 
    
    for label, numeric, categorical in feature_sets:
        features = numeric + categorical 
        
        # CV selected these settings for both feature sets by mean MAE. 
        mlp = build_mlp(numeric, categorical, (32, 16)) 
        tree = build_tree(numeric, categorical, 12, 10) 
        
        # linear CV used the same preprocessing as MLP CV. 
        preprocessor = clone(mlp.steps[0][1]) 
        linear = make_pipeline(preprocessor, LinearRegression())
        
        yield f"Linear {label}", features, linear
        yield f"Tree {label}", features, tree
        yield f"MLP {label}", features, mlp 

def main(): 
    train, test = load_partitions() 
    
    # Keep vehicle labels for error analysis. Only model features enter fit(). 
    predictions = test[["year", "make", "model", TARGET]].rename(
        columns={TARGET: "actual_mpg"}
    ).copy()
    
    scores = []
    for name, features, estimator in final_models():
        estimator.fit(train[features], train[TARGET])
        predicted = estimator.predict(test[features])
        
        scores.append({
            "model": name,
            "train_rows": len(train),
            "test_rows": len(test),
            "test_mae_mpg": mean_absolute_error(test[TARGET], predicted),
            "test_rmse_mpg": root_mean_squared_error(test[TARGET], predicted),
        }) 
        
        # MLP B was selected before evaluating the test set. 
        if name == "MLP B":
            predictions["predicted_mpg"] = predicted
            
    predictions["residual_mpg"] = (
        predictions["actual_mpg"] - predictions["predicted_mpg"]
        )
    predictions["absolute_error_mpg"] = predictions["residual_mpg"].abs() 
    
    scores = pd.DataFrame(scores)
    scores.to_csv(RESULTS / "heldout_metrics.csv", index=False)
    predictions.to_csv(
        RESULTS / "heldout_mlp_b_predictions.csv",
        index_label="id",
    )
    predictions.nlargest(5, "absolute_error_mpg").to_csv(
        RESULTS / "heldout_mlp_b_top5.csv",
        index_label="id",
    )
    
    print(scores.round(4).to_string(index=False))

if __name__ == "__main__":
    main()
