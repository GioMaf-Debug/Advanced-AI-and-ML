<strong> **DO NOT DISTRIBUTE OR PUBLICLY POST SOLUTIONS TO THESE LABS. MAKE ALL FORKS OF THIS REPOSITORY WITH SOLUTION CODE PRIVATE. PLEASE REFER TO THE STUDENT CODE OF CONDUCT AND ETHICAL EXPECTATIONS FOR COLLEGE OF INFORMATION TECHNOLOGY STUDENTS FOR SPECIFICS. ** </strong>

# WESTERN GOVERNORS UNIVERSITY

## D683 – ADVANCED AI AND ML

Welcome to Advanced AI and ML!

For specific task instructions and requirements for this assessment, please refer to the course page.

# AI Packaging Optimization (WGU D683 – Task 2)

Predict the smallest sustainable packaging class (Envelope, SmallBox, MediumBox, LargeBox) from order features.

## Requirements
- Python 3.10+ (tested with 3.11)
- CPU laptop (≥ 8 GB RAM). No GPU required.
- OS: Windows 11 / Ubuntu / macOS
- Libraries: see `requirements.txt`

## Quickstart
```bash
# 1) create venv and install deps
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2) train baseline & random forest
python src/train_model.py --data data/synthetic_packaging.csv

# 3) evaluate trained models (metrics & plots)
python src/evaluate_model.py --data data/synthetic_packaging.csv

# 4) k-fold cross-validation (5-fold)
python src/cross_validate.py --data data/synthetic_packaging.csv

# 5) hyperparameter tuning (RandomizedSearchCV)
python src/tune_model.py --data data/synthetic_packaging.csv

# 6) predict on new data
python src/predict.py --model models/random_forest_best.joblib --data data/synthetic_packaging.csv --out predictions.csv
