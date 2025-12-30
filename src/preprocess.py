import pandas as pd
import numpy as np

VALID_BOXES = ["Envelope","SmallBox","MediumBox","LargeBox"]

def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    expected = ["order_id","length_cm","width_cm","height_cm","weight_kg",
                "fragile","compressible","irregular_shape","distance_km",
                "historical_box","label_box"]
    for c in expected:
        if c not in df.columns:
            if c == "order_id":
                df[c] = np.arange(1, len(df)+1)
            elif c in ["length_cm","width_cm","height_cm","weight_kg","distance_km"]:
                df[c] = np.nan
            elif c in ["fragile","compressible","irregular_shape"]:
                df[c] = 0
            else:
                df[c] = np.nan

    num_cols = ["length_cm","width_cm","height_cm","weight_kg","distance_km"]
    bin_cols = ["fragile","compressible","irregular_shape"]

    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        df[c] = df[c].fillna(df[c].median())
        df.loc[df[c] < 0, c] = df[c].abs()
    for c in bin_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)

    for c in ["historical_box","label_box"]:
        df[c] = df[c].astype(str).str.strip()
        df[c] = (df[c]
            .str.replace("small box","SmallBox", case=False)
            .str.replace("medium box","MediumBox", case=False)
            .str.replace("large box","LargeBox", case=False)
            .str.replace("envelope","Envelope", case=False))
        df.loc[~df[c].isin(VALID_BOXES), c] = np.nan

    df["volume_cm3"] = df["length_cm"] * df["width_cm"] * df["height_cm"]
    df["density"] = np.round(df["weight_kg"] / (df["volume_cm3"]/1000 + 1e-6), 4)

    def derive_label(v, w, fragile):
        if (v < 2000) and (w < 0.5) and (fragile == 0):
            return "Envelope"
        elif (v < 8000) and (w < 2):
            return "SmallBox"
        elif (v < 27000) and (w < 8):
            return "MediumBox"
        else:
            return "LargeBox"

    mask = df["label_box"].isna()
    if mask.any():
        df.loc[mask,"label_box"] = [derive_label(v,w,f) for v,w,f in
            zip(df.loc[mask,"volume_cm3"], df.loc[mask,"weight_kg"], df.loc[mask,"fragile"])]

    df = df.drop_duplicates().reset_index(drop=True)
    df["order_id"] = np.arange(1, len(df)+1)
    return df

def get_features_and_target(df: pd.DataFrame):
    feature_cols = ["length_cm","width_cm","height_cm","weight_kg",
                    "volume_cm3","density","fragile","compressible",
                    "irregular_shape","distance_km"]
    X = df[feature_cols].copy()
    y = df["label_box"].astype("category")
    return X, y
