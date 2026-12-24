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
└── templates/
    ├── input.html
    └── output.html
```

The `data/` directory and its contents are not included in this repository.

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

## Data and model files

The app and ML scripts expect a `data/` directory at the project root. To run the app as-is, provide these files in `data/`:

```text
data/
├── preprocessor.pkl
├── call_model.pt
├── detail_model.pt
└── category_model.pt
```

To rebuild the models instead, provide `data/Tvs_Dataset_Cleaned.csv` with the required columns described below. The preprocessing, split, and training scripts generate the intermediate files and model weights in `data/`. The dataset and trained files are not downloaded automatically, so obtain or create them separately before running the relevant commands.

## Run the web app

After placing the required preprocessor and model files in `data/`, run from the repository root:

```bash
python app.py
```

Open the local address printed by Flask in your browser, enter a complaint description, and submit it to see the three predicted labels. The Flask development server is for local testing, not production deployment.

## Train and evaluate the models

The source CSV must be placed at `data/Tvs_Dataset_Cleaned.csv` and contain `ProblemDescription`, `CallCategory`, `ComplaintDetail`, and `ComplaintCategory` columns. Then run these commands from the repository root in order:

```bash
python Preprocessing.py
python Split.py
python train.py
python eval.py
```

Preprocessing builds the vocabulary and label encoders, splitting creates the training/validation/test data, and training saves the three model weights. Evaluation prints accuracy, macro F1, and per-class reports, then writes `data/eval_predictions.xlsx`. The dataset and generated artifacts are not tracked in this repository; provide the dataset yourself and generate the artifacts by following these steps. Before sharing any data or derived artifacts, verify that you are authorized to publish them.
