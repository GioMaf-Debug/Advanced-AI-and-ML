import argparse
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
import numpy as np
import pandas as pd
from preprocess import load_and_clean, get_features_and_target

def main(data_path: str):
    df = load_and_clean(data_path)
    X, y = get_features_and_target(df)

    num = ["length_cm","width_cm","height_cm","weight_kg","volume_cm3","density","distance_km"]
    pas = ["fragile","compressible","irregular_shape"]
    pre = ColumnTransformer([("num", StandardScaler(), num), ("pas","passthrough", pas)])

    rf = Pipeline([("pre", pre), ("clf", RandomForestClassifier(n_estimators=250, random_state=42))])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(rf, X, y, cv=cv, scoring="f1_macro")

    with open("reports/cv_scores.txt","w") as f:
        f.write("5-fold F1_macro: " + ", ".join([f"{s:.4f}" for s in scores]) + "\n")
        f.write(f"Mean: {scores.mean():.4f}\n")
    print("Cross-val written to reports/cv_scores.txt")

if __name__ == "__main__":
    import os
    os.makedirs("reports", exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    args = ap.parse_args()
    main(args.data)
