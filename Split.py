import os
import pickle
import torch
from sklearn.model_selection import train_test_split
import pandas as pd

# ─── Config ─────────────────────────────────────────────────────────────────────
DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
RAW_CSV     = os.path.join(DATA_PATH,  "Tvs_Dataset_Cleaned.csv")
PREPICKLE   = os.path.join(DATA_PATH, "preprocessor.pkl")
SPLIT_OUT   = os.path.join(DATA_PATH, "data_splits.pt")

# initial train / temp = 60 / 40
TEST_SIZE    = 0.4    
# split temp into val / test equally → each gets 20% of total
TEMP_SPLIT   = 0.5    
RANDOM_SEED  = 42
# ────────────────────────────────────────────────────────────────────────────────

def main():
    # 1) Load preprocessor artifacts
    with open(PREPICKLE, "rb") as f:
        art = pickle.load(f)
    stoi        = art["stoi"]
    call_le     = art["call_le"]
    detail_le   = art["detail_le"]
    category_le = art["category_le"]

    # 2) Load & filter raw CSV
    df = pd.read_csv(RAW_CSV).dropna(
        subset=["ProblemDescription", "CallCategory", "ComplaintDetail", "ComplaintCategory"]
    )

    X          = df["ProblemDescription"].tolist()
    y_call     = call_le.transform(df["CallCategory"])
    y_detail   = detail_le.transform(df["ComplaintDetail"])
    y_category = category_le.transform(df["ComplaintCategory"])

    # 3) Split into train (70%) / temp (30%) stratified on CallCategory
    X_train, X_temp, \
    yc_train, yc_temp, \
    yd_train, yd_temp, \
    ycat_train, ycat_temp = train_test_split(
        X, y_call, y_detail, y_category,
        test_size=TEST_SIZE,
        stratify=y_call,
        random_state=RANDOM_SEED
    )

    # 4) Split temp into val/test equally (each 15% of total)
    X_val, X_test, \
    yc_val, yc_test, \
    yd_val, yd_test, \
    ycat_val, ycat_test = train_test_split(
        X_temp, yc_temp, yd_temp, ycat_temp,
        test_size=TEMP_SPLIT,
        stratify=yc_temp,
        random_state=RANDOM_SEED
    )

    # 5) Bundle and save splits
    splits = {
        "X_train":       X_train,
        "y_call_train":  yc_train,
        "y_det_train":   yd_train,
        "y_cat_train":   ycat_train,
        "X_val":         X_val,
        "y_call_val":    yc_val,
        "y_det_val":     yd_val,
        "y_cat_val":     ycat_val,
        "X_test":        X_test,
        "y_call_test":   yc_test,
        "y_det_test":    yd_test,
        "y_cat_test":    ycat_test,
    }

    os.makedirs(os.path.dirname(SPLIT_OUT), exist_ok=True)
    torch.save(splits, SPLIT_OUT)

    print(f" Saved data splits → {SPLIT_OUT}")
    print(f"   • Train: {len(X_train)} samples")
    print(f"   • Val:   {len(X_val)} samples")
    print(f"   • Test:  {len(X_test)} samples")

if __name__ == "__main__":
    main()