# Lung Cancer Risk Prediction (AI-ML-029)

    pip install -r requirements.txt
    python train_model.py     # trains RF + XGBoost, writes models/ and outputs/figures/
    python app.py             # http://127.0.0.1:5000

Files: features.py (shared preprocessing + 7 risk features), train_model.py, app.py,
templates/, static/, data/survey_lung_cancer.csv, models/, sample_batch.csv (25 rows for the batch page).
Batch CSV coding: 1 = NO, 2 = YES (or the words YES/NO); gender M/F.
Educational prototype - not a diagnostic device.
