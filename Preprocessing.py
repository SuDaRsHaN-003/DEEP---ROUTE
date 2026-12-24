import re,os
import pickle
import pandas as pd
from collections import Counter
from sklearn.preprocessing import LabelEncoder

DATA_PATH  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
RAW_CSV    = os.path.join(DATA_PATH, "Tvs_Dataset_Cleaned.csv")
PICKLE_OUT = os.path.join(DATA_PATH, "preprocessor.pkl")
MIN_FREQ   = 1

def simple_tokenizer(text: str) -> list[str]:
    text = re.sub(r"[^\w\s]", "", text.lower())
    return text.strip().split()

def build_vocab(texts: list[str], min_freq: int = MIN_FREQ,
                specials: list[str] = ["<pad>", "<unk>"]):
    counter = Counter(tok for t in texts for tok in simple_tokenizer(t))
    itos = specials + [tok for tok, f in counter.items() if f >= min_freq]
    stoi = {tok: i for i, tok in enumerate(itos)}
    return stoi, itos

if __name__ == "__main__":
    # Load and filter
    df = pd.read_csv(RAW_CSV).dropna(
        subset=["ProblemDescription", "CallCategory", 
                "ComplaintDetail", "ComplaintCategory"]
    )

    # 1) LabelEncoders for all three targets
    call_le      = LabelEncoder().fit(df["CallCategory"])
    detail_le    = LabelEncoder().fit(df["ComplaintDetail"])
    category_le  = LabelEncoder().fit(df["ComplaintCategory"])

    # 2) Vocab from descriptions
    texts = df["ProblemDescription"].tolist()
    stoi, itos = build_vocab(texts, min_freq=MIN_FREQ)
    PAD_IDX = stoi["<pad>"]
    UNK_IDX = stoi["<unk>"]

    # 3) Bundle and dump
    artifacts = {
        "stoi":            stoi,
        "itos":            itos,
        "PAD_IDX":         PAD_IDX,
        "UNK_IDX":         UNK_IDX,
        "call_le":         call_le,
        "detail_le":       detail_le,
        "category_le":     category_le,
    }
    with open(PICKLE_OUT, "wb") as f:
        pickle.dump(artifacts, f)

    print(f"✅ Saved preprocessor to {PICKLE_OUT}")