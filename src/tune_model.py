import argparse, joblib, json
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from preprocess import load_and_clean, get_features_and_target

def main(data_path: str):
    df = load_and_clean(data_path)
    X, y = get_features_and_target(df)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    num = ["length_cm","width_cm","height_cm","weight_kg","volume_cm3","density","distance_km"]
    pas = ["fragile","compressible","irregular_shape"]
    pre = ColumnTransformer([("num", StandardScaler(), num), ("pas","passthrough", pas)])

    rf = Pipeline([("pre", pre), ("clf", RandomForestClassifier(random_state=42))])

    param_dist = {
        "clf__n_estimators": [150, 200, 250, 300],
        "clf__max_depth": [8, 12, 16, None],
        "clf__min_samples_split": [2, 5, 10]
    }

    rs = RandomizedSearchCV(rf, param_distributions=param_dist, n_iter=10,
                            scoring="f1_macro", cv=3, random_state=42, n_jobs=-1)
    rs.fit(Xtr, ytr)

    joblib.dump(rs.best_estimator_, "models/random_forest_best.joblib")
    with open("reports/tuning_summary.json","w") as f:
        json.dump({"best_params": rs.best_params_,
                   "best_cv_score_f1_macro": float(rs.best_score_)}, f, indent=2)

    print("Saved tuned model to models/random_forest_best.joblib and tuning_summary.json")

if __name__ == "__main__":
    import os
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    args = ap.parse_args()
    main(args.data)
