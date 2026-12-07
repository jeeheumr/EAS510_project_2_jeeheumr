import argparse 
import subprocess 
import sys 

import pandas as pd 
from sklearn.metrics import mean_absolute_error, root_mean_squared_error 

from config import FEATURES_A, RAW_CSV, ROOT, SEED, TARGET 
from src.final import final_models, load_partitions 
from src.tree_cv import CATEGORIES 

SAMPLE = ROOT / "data" / "sample" / "vehicles_sample.csv" 
METRICS = ROOT / "results" / "sample" / "metrics.csv" 
SHA256 = "e840f1532db12a92a5f57228f137ee08704dd070aa201d02fc5d6d8a5ebe8b74" 

def prepare_sample(): 
    train, test = load_partitions() 
    columns = [*FEATURES_A, "year", *CATEGORIES, TARGET] 
    
    parts = [ 
            train[columns].sample(1600, random_state=SEED).assign(partition="train"), 
            test[columns].sample(400, random_state=SEED).assign(partition="test"),
    ] 
    
    SAMPLE.parent.mkdir(parents=True, exist_ok=True) 
    pd.concat(parts).to_csv(SAMPLE, index_label="id") 
    print(f"Saved {SAMPLE}") 
    
def run_sample(): 
    data = pd.read_csv(SAMPLE, dtype={"id": str}) 
    data = data.set_index("id", verify_integrity=True) 
    train = data.loc[data["partition"] == "train"] 
    test = data.loc[data["partition"] == "test"] 
    
    rows = [] 
    for name, features, model in final_models(): 
        model.fit(train[features], train[TARGET]) 
        predicted = model.predict(test[features]) 
        rows.append({ "model": name, "train_rows": len(train), "test_rows": len(test), "mae_mpg": mean_absolute_error(test[TARGET], predicted), "rmse_mpg": root_mean_squared_error(test[TARGET], predicted), }) 
        
    scores = pd.DataFrame(rows) 
    METRICS.parent.mkdir(parents=True, exist_ok=True) 
    scores.to_csv(METRICS, index=False) 
    print(scores.round(4).to_string(index=False)) 
    print(f"Saved {METRICS}") 
        
def run_full(): 
    steps = [ 
        ["src.examine", "--input", str(RAW_CSV), "--expected-sha256", SHA256],
        ["src.baseline"],
        ["src.linear_cv"],
        ["src.tree_cv"],
        ["src.mlp"],
        ["src.final"],
        ["src.error_analysis"],
    ] 
    for step in steps: 
        subprocess.run([sys.executable, "-m", *step], cwd=ROOT, check=True) 
        
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-sample", action="store_true")
    mode.add_argument("--full", action="store_true")
    args = parser.parse_args()
    
    if args.prepare_sample:
        prepare_sample()
    elif args.full:
        run_full()
    else:
        run_sample()