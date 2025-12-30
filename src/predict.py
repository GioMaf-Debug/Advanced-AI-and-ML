import argparse, joblib, pandas as pd
from preprocess import load_and_clean, get_features_and_target

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    df = load_and_clean(args.data)
    X, y = get_features_and_target(df)

    model = joblib.load(args.model)
    preds = model.predict(X)
    out_df = df[["order_id"]].copy()
    out_df["predicted_box"] = preds
    out_df.to_csv(args.out, index=False)
    print("Wrote predictions to", args.out)
