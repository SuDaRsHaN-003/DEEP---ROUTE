from flask import Flask, render_template, request
import os, pickle, re, torch
from model import TextCNNClassifier, DetailCNNClassifier, CategoryCNNClassifier

app = Flask(__name__)
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# ─── Load Preprocessing + Models ────────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
with open(os.path.join(DATA_DIR, "preprocessor.pkl"), "rb") as f:
    preproc = pickle.load(f)

def simple_tokenizer(text):
    return re.sub(r"[^\w\s]", "", text.lower()).strip().split()

def encode(text):
    toks = simple_tokenizer(text)
    ids = [preproc["stoi"].get(t, preproc["UNK_IDX"]) for t in toks][:128]
    padded = ids + [preproc["PAD_IDX"]] * (128 - len(ids))
    return torch.tensor(padded).unsqueeze(0).to(DEVICE)

# Load models and set eval mode
def load_model(cls, path, **kwargs):
    model = cls(**kwargs)
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.to(DEVICE).eval()
    return model

call_model = load_model(
    TextCNNClassifier,
    os.path.join(DATA_DIR, "call_model.pt"),
    vocab_size=len(preproc["itos"]),
    embed_dim=128,
    num_classes=len(preproc["call_le"].classes_),
    pad_idx=preproc["PAD_IDX"]
)

detail_model = load_model(
    DetailCNNClassifier,
    os.path.join(DATA_DIR, "detail_model.pt"),
    vocab_size=len(preproc["itos"]),
    embed_dim=128,
    num_call_classes=len(preproc["call_le"].classes_),
    call_emb_dim=32,
    num_detail_classes=len(preproc["detail_le"].classes_),
    pad_idx=preproc["PAD_IDX"]
)

category_model = load_model(
    CategoryCNNClassifier,
    os.path.join(DATA_DIR, "category_model.pt"),
    vocab_size=len(preproc["itos"]),
    embed_dim=128,
    num_call_classes=len(preproc["call_le"].classes_),
    call_emb_dim=32,
    num_detail_classes=len(preproc["detail_le"].classes_),
    detail_emb_dim=32,
    num_cat_classes=len(preproc["category_le"].classes_),
    pad_idx=preproc["PAD_IDX"]
)

# ─── Routes ─────────────────────────────────────────────────────────────────────
@app.route("/", methods=["GET"])
def form():
    return render_template("input.html")

@app.route("/predict", methods=["POST"])
def predict():
    desc = request.form["desc"]
    x = encode(desc)

    with torch.no_grad():
        p_call = call_model(x).argmax(dim=1).item()
        t_call = torch.tensor([p_call], device=DEVICE)
        p_detail = detail_model(x, t_call).argmax(dim=1).item()
        t_detail = torch.tensor([p_detail], device=DEVICE)
        p_cat = category_model(x, t_call, t_detail).argmax(dim=1).item()
        print(preproc["category_le"].classes_)
    return render_template(
        "output.html",
        desc=desc,
        call=preproc["call_le"].classes_[p_call],
        detail=preproc["detail_le"].classes_[p_detail],
        category=preproc["category_le"].classes_[p_cat],
    )

if __name__ == "__main__":
    app.run(debug=True)