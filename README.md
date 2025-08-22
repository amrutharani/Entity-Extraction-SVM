# Entity Extraction and Classification — SVM (Autumn 2025)

An SVM-based entity recognizer with lexical, *syntactic-lite*, and contextual features. Trains on CoNLL-style IOB files.

## Features
- **Lexical:** lowercase, is_capitalized, is_all_caps, is_all_lower, prefix/suffix (2–4), token shape, is_numeric
- **Contextual:** +/-2 token window features
- **Syntactic-lite:** simple heuristics for capitalization/shape; (optional) POS from spaCy if available
- **Error analysis:** confusion matrix + most confused label pairs

## Quickstart
```bash
# (optional) create venv
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate

pip install -r requirements.txt
# Train on sample data
python src/train.py --train data/sample/train.txt --dev data/sample/dev.txt --out models/svm_ner.pkl

# Evaluate
python src/evaluate.py --model models/svm_ner.pkl --test data/sample/test.txt --report reports/test_report.json

# Predict on your own sentence file (one token per line; empty line between sentences)
python src/predict.py --model models/svm_ner.pkl --input data/sample/raw.txt --output predictions.txt
```

> To train on the real CoNLL 2003 dataset, place the files in `data/conll2003/` and point `--train/--dev/--test` to them. This repo includes a tiny toy dataset just to show the pipeline runs end-to-end.

## Data format
CoNLL-style with columns: `token tag` (whitespace-delimited). Sentence boundary indicated by a blank line.

```
John B-PER
lives O
in O
London B-LOC

ACME B-ORG
Corp I-ORG
...
```

## Repo structure
```
entity_extraction_svm/
  ├── src/
  │   ├── features.py
  │   ├── io_utils.py
  │   ├── train.py
  │   ├── evaluate.py
  │   └── predict.py
  ├── data/
  │   └── sample/  # tiny toy set
  ├── models/
  ├── reports/
  ├── requirements.txt
  ├── .gitignore
  └── README.md
```

## Notes
- Uses `LinearSVC` with class weighting and `CalibratedClassifierCV` for probability estimates (for error analysis).
- If `spacy` and `en_core_web_sm` are installed, you can enable POS-based features with `--use-spacy-pos`.
