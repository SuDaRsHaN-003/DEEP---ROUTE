#Built in modules
import os
import re
import pickle
import torch
from sklearn.metrics import accuracy_score, f1_score, classification_report
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import PatternFill

from model import (  # imported from model.py
    TextCNNClassifier,
    DetailCNNClassifier,
    CategoryCNNClassifier,
)

# ─── Config ─────────────────────────────────────────────────────────────────────
DATA_PATH     = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
PREPICKLE     = os.path.join(DATA_PATH, "preprocessor.pkl")
SPLITS_FILE   = os.path.join(DATA_PATH, "data_splits.pt")
CALL_MODEL    = os.path.join(DATA_PATH, "call_model.pt")
DETAIL_MODEL  = os.path.join(DATA_PATH, "detail_model.pt")
CATEGORY_MODEL= os.path.join(DATA_PATH, "category_model.pt")

DEVICE    = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
MAX_LEN   = 128
# ────────────────────────────────────────────────────────────────────────────────

def simple_tokenizer(text: str) -> list[str]:
    text = re.sub(r"[^\w\s]", "", text.lower())
    return text.strip().split()

def encode_text(text: str, stoi: dict, unk: int, pad: int) -> torch.Tensor:
    toks = simple_tokenizer(text)
    ids  = [stoi.get(tok, unk) for tok in toks][:MAX_LEN]
    ids += [pad] * (MAX_LEN - len(ids))
    return torch.tensor(ids, dtype=torch.long)

def load_models(preproc: dict):
    vocab_size = len(preproc["itos"])
    pad_idx    = preproc["PAD_IDX"]

    # Stage 1: call model
    call_model = TextCNNClassifier(
        vocab_size=vocab_size,
        embed_dim=128,
        num_classes=len(preproc["call_le"].classes_),
        pad_idx=pad_idx
    )
    call_model.load_state_dict(torch.load(CALL_MODEL, map_location=DEVICE))
    call_model.to(DEVICE).eval()

    # Stage 2: detail model
    detail_model = DetailCNNClassifier(
        vocab_size=vocab_size,
        embed_dim=128,
        num_call_classes=len(preproc["call_le"].classes_),
        call_emb_dim=32,
        num_detail_classes=len(preproc["detail_le"].classes_),
        pad_idx=pad_idx
    )
    detail_model.load_state_dict(torch.load(DETAIL_MODEL, map_location=DEVICE))
    detail_model.to(DEVICE).eval()

    # Stage 3: category model
    category_model = CategoryCNNClassifier(
        vocab_size=vocab_size,
        embed_dim=128,
        num_call_classes=len(preproc["call_le"].classes_),
        call_emb_dim=32,
        num_detail_classes=len(preproc["detail_le"].classes_),
        detail_emb_dim=32,
        num_cat_classes=len(preproc["category_le"].classes_),
        pad_idx=pad_idx
    )
    category_model.load_state_dict(torch.load(CATEGORY_MODEL, map_location=DEVICE))
    category_model.to(DEVICE).eval()

    return call_model, detail_model, category_model

def main():
    # 1) Load artifacts & test split
    with open(PREPICKLE, "rb") as f:
        preproc = pickle.load(f)
    splits = torch.load(SPLITS_FILE,weights_only=False)

    X_test         = splits["X_test"]
    y_call_true    = splits["y_call_test"]
    y_detail_true  = splits["y_det_test"]
    y_category_true= splits["y_cat_test"]

    # 2) Load models
    call_model, detail_model, category_model = load_models(preproc)

    # 3) Run cascade predictions
    call_preds, detail_preds, category_preds = [], [], []

    for text in X_test:
        x = encode_text(text, preproc["stoi"], preproc["UNK_IDX"], preproc["PAD_IDX"])
        x = x.unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            # Stage 1
            logits_call = call_model(x)
            p_call = logits_call.argmax(dim=1).item()

            # Stage 2
            t_call = torch.tensor([p_call], device=DEVICE)
            logits_det = detail_model(x, t_call)
            p_det = logits_det.argmax(dim=1).item()

            # Stage 3
            t_det = torch.tensor([p_det], device=DEVICE)
            logits_cat = category_model(x, t_call, t_det)
            p_cat = logits_cat.argmax(dim=1).item()

        call_preds.append(p_call)
        detail_preds.append(p_det)
        category_preds.append(p_cat)

    # 4) Compute & display metrics
    def report(name, y_true, y_pred, label_encoder):
        acc = accuracy_score(y_true, y_pred)
        f1  = f1_score(y_true, y_pred, average="macro")
        print(f"{name:16s} ➞  Accuracy: {acc*100 :.4f}%  F1 (macro): {f1:.4f}")
    
        labels = list(range(len(label_encoder.classes_)))
        print(classification_report(
            y_true, y_pred,
            labels=labels,
            target_names=label_encoder.classes_,
            zero_division=0
        ))

    print("\n=== Evaluation Results ===\n")
    report("CallCategory",    y_call_true,     call_preds,     preproc["call_le"])
    report("ComplaintDetail", y_detail_true,   detail_preds,   preproc["detail_le"])
    report("ComplaintCategory", y_category_true, category_preds, preproc["category_le"])

    df_out = pd.DataFrame({
    "Description": splits["X_test"],
    "True CallCategory": [preproc["call_le"].classes_[y] for y in splits["y_call_test"]],
    "Predicted CallCategory": [preproc["call_le"].classes_[y] for y in call_preds],
    "True ComplaintDetail": [preproc["detail_le"].classes_[y] for y in splits["y_det_test"]],
    "Predicted ComplaintDetail": [preproc["detail_le"].classes_[y] for y in detail_preds],
    "True ComplaintCategory": [preproc["category_le"].classes_[y] for y in splits["y_cat_test"]],
    "Predicted ComplaintCategory": [preproc["category_le"].classes_[y] for y in category_preds],
})

    out_path = os.path.join(DATA_PATH, "eval_predictions.xlsx")
    df_out.to_excel(out_path, index=False)
    print(f"\n📁 Saved Excel results to → {out_path}")

    # Load workbook and apply red fill for each mismatch
    wb = load_workbook(out_path)
    ws = wb.active
    red_fill = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")

    # Define column pairs: (true, pred)
    cols = {
        "CallCategory": ("B", "C"),
        "ComplaintDetail": ("D", "E"),
        "ComplaintCategory": ("F", "G"),
    }

    for row in range(2, ws.max_row + 1):
        for true_col, pred_col in cols.values():
            if ws[f"{true_col}{row}"].value != ws[f"{pred_col}{row}"].value:
                ws[f"{pred_col}{row}"].fill = red_fill

    wb.save(out_path)
    print(f"📁 Highlighted mismatches saved to → {out_path}")


if __name__ == "__main__":
    main()