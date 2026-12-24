# DEEP-ROUTE

DEEP-ROUTE is a Flask web app that classifies a written vehicle complaint using a cascade of three PyTorch text-CNN models. Given a problem description, it predicts a call category, complaint detail, and complaint category.

## Features

- Browser form for submitting a complaint description and viewing its predictions.
- Three-stage classification pipeline: call category, complaint detail, then complaint category.
- Preprocessing, train/validation/test splitting, model training, and evaluation scripts.
- Evaluation metrics and an Excel workbook of predictions with mismatches highlighted.
- Uses CUDA when available and otherwise runs on CPU.

## Project layout

```text
DEEP-ROUTE/
├── app.py
├── Preprocessing.py
├── Split.py
├── train.py
├── eval.py
├── model.py
├── data/
│   ├── Tvs_Dataset_Cleaned.csv
│   ├── preprocessor.pkl
│   ├── call_model.pt
│   ├── detail_model.pt
│   ├── category_model.pt
│   └── ...
└── templates/
    ├── input.html
    └── output.html
```

## Requirements

- Python 3.10 or later
- Flask
- pandas
- scikit-learn
- PyTorch
- openpyxl

Install the Python dependencies in a virtual environment:

```bash
python -m venv .venv
```

Activate it, then install the packages:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS/Linux
source .venv/bin/activate

python -m pip install Flask pandas scikit-learn torch openpyxl
```

Choose a PyTorch installation suited to your operating system and CUDA setup if you need GPU support; CPU inference and training are also supported.

## Run the web app

The supplied preprocessor and model weights are used for inference. From the repository root, start the development server:

```bash
python app.py
```

Open the local address printed by Flask in your browser, enter a complaint description, and submit it to see the three predicted labels. The Flask development server is for local testing, not production deployment.

## Rebuild and evaluate the models

The dataset CSV must contain `ProblemDescription`, `CallCategory`, `ComplaintDetail`, and `ComplaintCategory` columns. Run the scripts from the repository root in order:

```bash
python Preprocessing.py
python Split.py
python train.py
python eval.py
```

Preprocessing builds the vocabulary and label encoders; splitting creates training, validation, and test sets; training saves the three model weights. Evaluation prints accuracy, macro F1, and per-class reports, then writes `data/eval_predictions.xlsx`.

## Data and artifacts

The `data/` directory contains the dataset and serialized preprocessing, split, model, and evaluation artifacts. Before publishing this repository, verify that you are authorized to share the dataset and any derived artifacts, and remove or exclude anything that should not be public.
