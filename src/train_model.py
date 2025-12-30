import argparse, os, joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import pandas as pd
from preprocess import load_and_clean, get_features_and_target

def main(data_path: str):
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)
    os.makedirs("plots", exist_ok=True)

    df = load_and_clean(data_path)
    X, y = get_features_and_target(df)
    pd.concat([X, y], axis=1).to_csv("data_preprocessed_snapshot.csv", index=False)

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    num = ["length_cm","width_cm","height_cm","weight_kg","volume_cm3","density","distance_km"]
    pas = ["fragile","compressible","irregular_shape"]
    pre = ColumnTransformer([("num", StandardScaler(), num), ("pas","passthrough", pas)])

    lr = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000, multi_class="multinomial"))])
    rf = Pipeline([("pre", pre), ("clf", RandomForestClassifier(n_estimators=250, random_state=42))])

    lr.fit(Xtr, ytr)
    rf.fit(Xtr, ytr)

    joblib.dump(lr, "models/logistic_regression.joblib")
    joblib.dump(rf, "models/random_forest_model.joblib")
    print("Saved models to models/")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    args = ap.parse_args()
    main(args.data)
