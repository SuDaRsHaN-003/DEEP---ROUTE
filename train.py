import os
import pickle
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score

from model import (
    TextCNNClassifier,
    DetailCNNClassifier,
    CategoryCNNClassifier,
)

# ─── Config ─────────────────────────────────────────────────────────────────────
DATA_PATH    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
PREPICKLE    = os.path.join(DATA_PATH, "preprocessor.pkl")
SPLITS_FILE  = os.path.join(DATA_PATH, "data_splits.pt")
OUTPUT_DIR   = DATA_PATH
BATCH_SIZE   = 64
EMBED_DIM    = 128
CALL_EMB_DIM = 32
DET_EMB_DIM  = 32
LR           = 1e-3
EPOCHS       = 7
MAX_LEN      = 128
DEVICE       = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
# ────────────────────────────────────────────────────────────────────────────────

def simple_tokenizer(text: str) -> list[str]:
    return text.strip().split()

class TextSplitDataset(Dataset):
    """For call-stage: returns (text, call_label)."""
    def __init__(self, texts, labels, stoi, UNK_IDX, PAD_IDX, max_len):
        self.texts, self.labels = texts, labels
        self.stoi, self.UNK_IDX = stoi, UNK_IDX
        self.PAD_IDX, self.max_len = PAD_IDX, max_len

    def __len__(self): return len(self.texts)

    def __getitem__(self, idx):
        toks = simple_tokenizer(self.texts[idx])
        ids  = [self.stoi.get(t, self.UNK_IDX) for t in toks][:self.max_len]
        ids += [self.PAD_IDX] * (self.max_len - len(ids))
        return torch.tensor(ids, dtype=torch.long), torch.tensor(self.labels[idx], dtype=torch.long)

class DetailDataset(Dataset):
    """For detail-stage: returns (text, call_label, detail_label)."""
    def __init__(self, texts, call_labels, det_labels, stoi, UNK_IDX, PAD_IDX, max_len):
        self.texts, self.call_labels, self.det_labels = texts, call_labels, det_labels
        self.stoi, self.UNK_IDX = stoi, UNK_IDX
        self.PAD_IDX, self.max_len = PAD_IDX, max_len

    def __len__(self): return len(self.texts)

    def __getitem__(self, idx):
        toks = simple_tokenizer(self.texts[idx])
        ids  = [self.stoi.get(t, self.UNK_IDX) for t in toks][:self.max_len]
        ids += [self.PAD_IDX] * (self.max_len - len(ids))
        return (
            torch.tensor(ids, dtype=torch.long),
            torch.tensor(self.call_labels[idx], dtype=torch.long),
            torch.tensor(self.det_labels[idx], dtype=torch.long),
        )

class CategoryDataset(Dataset):
    """For category-stage: returns (text, call_label, detail_label, cat_label)."""
    def __init__(self, texts, call_labels, det_labels, cat_labels, stoi, UNK_IDX, PAD_IDX, max_len):
        self.texts = texts
        self.call_labels, self.det_labels, self.cat_labels = call_labels, det_labels, cat_labels
        self.stoi, self.UNK_IDX = stoi, UNK_IDX
        self.PAD_IDX, self.max_len = PAD_IDX, max_len

    def __len__(self): return len(self.texts)

    def __getitem__(self, idx):
        toks = simple_tokenizer(self.texts[idx])
        ids  = [self.stoi.get(t, self.UNK_IDX) for t in toks][:self.max_len]
        ids += [self.PAD_IDX] * (self.max_len - len(ids))
        return (
            torch.tensor(ids, dtype=torch.long),
            torch.tensor(self.call_labels[idx], dtype=torch.long),
            torch.tensor(self.det_labels[idx], dtype=torch.long),
            torch.tensor(self.cat_labels[idx], dtype=torch.long),
        )

def build_loader(dataset, shuffle=False):
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle)

def train_call(stage_name, model, train_loader, val_loader):
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=LR)
    model.to(DEVICE)

    for epoch in range(1, EPOCHS+1):
        model.train()
        losses = []
        for X, y in train_loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            logits = model(X)
            loss = criterion(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        model.eval()
        preds, labels = [], []
        with torch.no_grad():
            for Xv, yv in val_loader:
                Xv, yv = Xv.to(DEVICE), yv.to(DEVICE)
                p = model(Xv).argmax(dim=1).cpu().tolist()
                preds += p; labels += yv.cpu().tolist()

        acc = accuracy_score(labels, preds)
        f1  = f1_score(labels, preds, average="macro")
        print(f"[{stage_name}] Epoch {epoch}/{EPOCHS}"
              f" loss={sum(losses)/len(losses):.4f}"
              f" val_acc={acc:.4f} val_f1={f1:.4f}")

    path = os.path.join(OUTPUT_DIR, f"{stage_name}_model.pt")
    torch.save(model.state_dict(), path)
    print(f" Saved {stage_name} → {path}\n")

def train_detail(stage_name, model, train_loader, val_loader):
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=LR)
    model.to(DEVICE)

    for epoch in range(1, EPOCHS+1):
        model.train()
        losses = []
        for X, call_y, det_y in train_loader:
            X, call_y, det_y = X.to(DEVICE), call_y.to(DEVICE), det_y.to(DEVICE)
            logits = model(X, call_y)
            loss = criterion(logits, det_y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        model.eval()
        preds, labels = [], []
        with torch.no_grad():
            for Xv, call_v, det_v in val_loader:
                Xv, call_v, det_v = Xv.to(DEVICE), call_v.to(DEVICE), det_v.to(DEVICE)
                p = model(Xv, call_v).argmax(dim=1).cpu().tolist()
                preds += p; labels += det_v.cpu().tolist()

        acc = accuracy_score(labels, preds)
        f1  = f1_score(labels, preds, average="macro")
        print(f"[{stage_name}] Epoch {epoch}/{EPOCHS}"
              f" loss={sum(losses)/len(losses):.4f}"
              f" val_acc={acc:.4f} val_f1={f1:.4f}")

    path = os.path.join(OUTPUT_DIR, f"{stage_name}_model.pt")
    torch.save(model.state_dict(), path)
    print(f" Saved {stage_name} → {path}\n")

def train_category(stage_name, model, train_loader, val_loader):
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=LR)
    model.to(DEVICE)

    for epoch in range(1, EPOCHS+1):
        model.train()
        losses = []
        for X, call_y, det_y, cat_y in train_loader:
            X, call_y, det_y, cat_y = (
                X.to(DEVICE), call_y.to(DEVICE),
                det_y.to(DEVICE), cat_y.to(DEVICE)
            )
            logits = model(X, call_y, det_y)
            loss = criterion(logits, cat_y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        model.eval()
        preds, labels = [], []
        with torch.no_grad():
            for Xv, call_v, det_v, cat_v in val_loader:
                Xv, call_v, det_v, cat_v = (
                    Xv.to(DEVICE), call_v.to(DEVICE),
                    det_v.to(DEVICE), cat_v.to(DEVICE)
                )
                p = model(Xv, call_v, det_v).argmax(dim=1).cpu().tolist()
                preds += p; labels += cat_v.cpu().tolist()

        acc = accuracy_score(labels, preds)
        f1  = f1_score(labels, preds, average="macro")
        print(f"[{stage_name}] Epoch {epoch}/{EPOCHS}"
              f" loss={sum(losses)/len(losses):.4f}"
              f" val_acc={acc:.4f} val_f1={f1:.4f}")

    path = os.path.join(OUTPUT_DIR, f"{stage_name}_model.pt")
    torch.save(model.state_dict(), path)
    print(f" Saved {stage_name} → {path}\n")

def main():
    # load artifacts & splits
    with open(PREPICKLE, "rb") as f:
        preproc = pickle.load(f)
    
    splits = torch.load(SPLITS_FILE,weights_only=False)

    # Stage 1: CallCategory
    call_model = TextCNNClassifier(
        vocab_size  = len(preproc["itos"]),
        embed_dim   = EMBED_DIM,
        num_classes = len(preproc["call_le"].classes_),
        pad_idx     = preproc["PAD_IDX"]
    )
    train_call(
        "call",
        call_model,
        build_loader(TextSplitDataset(
            splits["X_train"], splits["y_call_train"],
            preproc["stoi"], preproc["UNK_IDX"], preproc["PAD_IDX"], MAX_LEN
        ), shuffle=True),
        build_loader(TextSplitDataset(
            splits["X_val"], splits["y_call_val"],
            preproc["stoi"], preproc["UNK_IDX"], preproc["PAD_IDX"], MAX_LEN
        ))
    )

    # Stage 2: ComplaintDetail
    detail_model = DetailCNNClassifier(
        vocab_size          = len(preproc["itos"]),
        embed_dim           = EMBED_DIM,
        num_call_classes    = len(preproc["call_le"].classes_),
        call_emb_dim        = CALL_EMB_DIM,
        num_detail_classes  = len(preproc["detail_le"].classes_),
        pad_idx             = preproc["PAD_IDX"]
    )
    train_detail(
        "detail",
        detail_model,
        build_loader(DetailDataset(
            splits["X_train"], splits["y_call_train"], splits["y_det_train"],
            preproc["stoi"], preproc["UNK_IDX"], preproc["PAD_IDX"], MAX_LEN
        ), shuffle=True),
        build_loader(DetailDataset(
            splits["X_val"], splits["y_call_val"], splits["y_det_val"],
            preproc["stoi"], preproc["UNK_IDX"], preproc["PAD_IDX"], MAX_LEN
        ))
    )

    # Stage 3: ComplaintCategory
    category_model = CategoryCNNClassifier(
        vocab_size          = len(preproc["itos"]),
        embed_dim           = EMBED_DIM,
        num_call_classes    = len(preproc["call_le"].classes_),
        call_emb_dim        = CALL_EMB_DIM,
        num_detail_classes  = len(preproc["detail_le"].classes_),
        detail_emb_dim      = DET_EMB_DIM,
        num_cat_classes     = len(preproc["category_le"].classes_),
        pad_idx             = preproc["PAD_IDX"]
    )
    train_category(
        "category",
        category_model,
        build_loader(CategoryDataset(
            splits["X_train"], splits["y_call_train"],
            splits["y_det_train"], splits["y_cat_train"],
            preproc["stoi"], preproc["UNK_IDX"], preproc["PAD_IDX"], MAX_LEN
        ), shuffle=True),
        build_loader(CategoryDataset(
            splits["X_val"], splits["y_call_val"],
            splits["y_det_val"], splits["y_cat_val"],
            preproc["stoi"], preproc["UNK_IDX"], preproc["PAD_IDX"], MAX_LEN
        ))
    )

if __name__ == "__main__":
    main()