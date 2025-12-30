import argparse, joblib
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import pandas as pd
import matplotlib.pyplot as plt
from preprocess import load_and_clean, get_features_and_target

def evaluate(model_path: str, data_path: str, name: str):
    df = load_and_clean(data_path)
    X, y = get_features_and_target(df)
    model = joblib.load(model_path)

    y_pred = model.predict(X)
    rpt = classification_report(y, y_pred, digits=4, zero_division=0)
    with open(f"reports/{name}_classification_report.txt","w") as f:
        f.write(rpt)

    cm = confusion_matrix(y, y_pred, labels=y.cat.categories)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=y.cat.categories)
    fig, ax = plt.subplots(figsize=(5,4))
    disp.plot(ax=ax, colorbar=False)
    plt.title(f"{name} – Confusion Matrix")
    plt.tight_layout()
    plt.savefig(f"plots/{name}_confusion_matrix.png", dpi=200)
    plt.close(fig)

if __name__ == "__main__":
    import os, argparse
    os.makedirs("reports", exist_ok=True)
    os.makedirs("plots", exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    args = ap.parse_args()

    evaluate("models/logistic_regression.joblib", args.data, "LogisticRegression")
    evaluate("models/random_forest_model.joblib", args.data, "RandomForest")
    print("Saved reports to reports/ and plots to plots/")
