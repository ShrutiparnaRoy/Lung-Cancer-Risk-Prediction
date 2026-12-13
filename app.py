"""
app.py  -  Flask web application for Lung Cancer Risk Prediction
----------------------------------------------------------------
Routes
    GET  /                    single-patient form
    POST /predict             risk result page (High / Low + confidence)
    POST /report/single       downloadable HTML report for one patient
    GET  /batch               CSV upload page
    POST /batch               batch prediction (population screening)
    GET  /batch/<id>/csv      download predictions as CSV
    GET  /batch/<id>/report   download HTML screening report
    POST /api/predict         JSON API
    GET  /health              liveness probe

Run:    python train_model.py     (once, creates models/)
        python app.py             (http://127.0.0.1:5000)

DISCLAIMER: educational project - NOT a diagnostic device.
"""
import io
import json
import os
import re
import uuid
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from flask import (Flask, abort, jsonify, make_response, render_template,
                   request, send_file)

import features as F

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "models")
REPORT_DIR = os.path.join(BASE, "reports")
os.makedirs(REPORT_DIR, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024      # 2 MB upload limit
MAX_BATCH_ROWS = 5000
# ----------------------------------------------------------------------------
# Load artefacts. Both the SCALER and the MODEL are needed at inference time.
# ----------------------------------------------------------------------------
try:
    SCALER = joblib.load(os.path.join(MODEL_DIR, "scaler.joblib"))
    MODEL = joblib.load(os.path.join(MODEL_DIR, "model.joblib"))
    INFO = json.load(open(os.path.join(MODEL_DIR, "model_info.json")))
    METRICS = json.load(open(os.path.join(MODEL_DIR, "metrics.json")))
except FileNotFoundError:           # pragma: no cover
    raise SystemExit("Model files not found. Run:  python train_model.py")

BEST = INFO["best_model"]
BEST_METRICS = METRICS["models"][BEST]

# Human-readable labels for the form (order = order on screen)
YESNO_FIELDS = [
    ("smoking", "Smoking"), ("yellow_fingers", "Yellow fingers"),
    ("anxiety", "Anxiety"), ("peer_pressure", "Peer pressure"),
    ("chronic_disease", "Chronic disease"), ("fatigue", "Fatigue"),
    ("allergy", "Allergy"), ("wheezing", "Wheezing"),
    ("alcohol_consuming", "Alcohol consumption"), ("coughing", "Coughing"),
    ("shortness_of_breath", "Shortness of breath"),
    ("swallowing_difficulty", "Swallowing difficulty"),
    ("chest_pain", "Chest pain"),
]
LABELS = dict(YESNO_FIELDS)
ALIASES = {"alcohol": "alcohol_consuming", "gender_": "gender"}


# ----------------------------------------------------------------------------
# core inference
# ----------------------------------------------------------------------------
def predict_dataframe(raw: pd.DataFrame) -> pd.DataFrame:
    """raw survey-format dataframe -> dataframe with risk, probability, ..."""
    raw = F.standardise_columns(raw).rename(columns=ALIASES)
    raw = raw.drop(columns=[F.TARGET], errors="ignore")
    if "age" in raw.columns:                      # JSON/CSV may deliver text
        raw["age"] = pd.to_numeric(raw["age"], errors="coerce")
    F.validate_inputs(raw)
    raw = F.handle_missing(raw)
    enc = F.add_risk_features(F.encode(raw[F.RAW_FEATURES].copy(), with_target=False))
    Xs = SCALER.transform(enc[F.MODEL_FEATURES])
    p = MODEL.predict_proba(Xs)[:, 1]                  # P(lung cancer = YES)
    out = raw[F.RAW_FEATURES].copy()
    out["probability"] = np.round(p, 4)
    out["risk"] = np.where(p >= 0.5, "High", "Low")
    out["confidence"] = np.round(np.where(p >= 0.5, p, 1 - p), 4)
    out["total_risk_score"] = enc["total_risk_score"].values
    return out


def form_to_frame(values: dict) -> pd.DataFrame:
    row = {"gender": values.get("gender", ""), "age": values.get("age", "")}
    for k, _ in YESNO_FIELDS:
        row[k] = values.get(k, "")
    if any(str(v).strip() == "" for v in row.values()):
        raise ValueError("Please answer every question.")
    try:
        row["age"] = float(row["age"])
    except ValueError:
        raise ValueError("Age must be a number.")
    return pd.DataFrame([row])


def single_context(values):
    df = form_to_frame(values)
    res = predict_dataframe(df).iloc[0]
    yes_list = [LABELS[k] for k, _ in YESNO_FIELDS
                if str(values[k]).upper() in ("YES", "2")]
    return {
        "risk": res["risk"], "probability": float(res["probability"]),
        "confidence": float(res["confidence"]),
        "score": float(res["total_risk_score"]),
        "values": values, "yes_list": yes_list, "labels": LABELS,
        "age": values["age"], "gender": "Male" if str(values["gender"]).upper().startswith("M") else "Female",
        "model": BEST, "generated": datetime.now().strftime("%d %b %Y, %H:%M"),
        "acc": BEST_METRICS["accuracy"], "f1": BEST_METRICS["f1"],
        "auc": BEST_METRICS["roc_auc"],
    }


# ----------------------------------------------------------------------------
# routes
# ----------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html", fields=YESNO_FIELDS, model=BEST,
                           m=BEST_METRICS, error=None, v={})


@app.route("/predict", methods=["POST"])
def predict():
    try:
        ctx = single_context(request.form.to_dict())
    except ValueError as e:
        return render_template("index.html", fields=YESNO_FIELDS, model=BEST,
                               m=BEST_METRICS, error=str(e), v=request.form), 400
    return render_template("result.html", **ctx)


@app.route("/report/single", methods=["POST"])
def report_single():
    try:
        ctx = single_context(request.form.to_dict())
    except ValueError as e:
        abort(400, str(e))
    html = render_template("report.html", **ctx)
    fname = f"lung_risk_report_{datetime.now():%Y%m%d_%H%M%S}.html"
    with open(os.path.join(REPORT_DIR, fname), "w", encoding="utf-8") as fh:
        fh.write(html)                                  # keep a server copy
    resp = make_response(html)
    resp.headers["Content-Type"] = "text/html; charset=utf-8"
    resp.headers["Content-Disposition"] = f"attachment; filename={fname}"
    return resp


@app.route("/batch", methods=["GET", "POST"])
def batch():
    if request.method == "GET":
        return render_template("batch.html", error=None)
    f = request.files.get("file")
    if f is None or f.filename == "":
        return render_template("batch.html", error="Please choose a CSV file."), 400
    if not f.filename.lower().endswith(".csv"):
        return render_template("batch.html", error="Only .csv files are accepted."), 400
    try:
        raw = pd.read_csv(f)
        if len(raw) == 0:
            raise ValueError("The file contains no rows.")
        if len(raw) > MAX_BATCH_ROWS:
            raise ValueError(f"At most {MAX_BATCH_ROWS} rows are allowed per upload.")
        res = predict_dataframe(raw)
    except Exception as e:                              # bad csv / bad values
        return render_template("batch.html", error=f"Could not process file: {e}"), 400

    bid = uuid.uuid4().hex[:12]
    res.to_csv(os.path.join(REPORT_DIR, f"batch_{bid}.csv"), index=False)
    n_high = int((res["risk"] == "High").sum())
    summary = {"n": len(res), "high": n_high, "low": len(res) - n_high,
               "pct_high": 100 * n_high / len(res),
               "mean_prob": float(res["probability"].mean())}
    top = res.sort_values("probability", ascending=False).head(20).reset_index(drop=True)
    html = render_template("batch_report.html", summary=summary, rows=top.to_dict("records"),
                           model=BEST, generated=datetime.now().strftime("%d %b %Y, %H:%M"))
    with open(os.path.join(REPORT_DIR, f"batch_{bid}.html"), "w", encoding="utf-8") as fh:
        fh.write(html)
    return render_template("batch_result.html", summary=summary, rows=top.to_dict("records"),
                           bid=bid, model=BEST)


@app.route("/batch/<bid>/csv")
def batch_csv(bid):
    if not re.fullmatch(r"[0-9a-f]{12}", bid):
        abort(404)
    p = os.path.join(REPORT_DIR, f"batch_{bid}.csv")
    if not os.path.exists(p):
        abort(404)
    return send_file(p, as_attachment=True, download_name=f"predictions_{bid}.csv")


@app.route("/batch/<bid>/report")
def batch_report(bid):
    if not re.fullmatch(r"[0-9a-f]{12}", bid):
        abort(404)
    p = os.path.join(REPORT_DIR, f"batch_{bid}.html")
    if not os.path.exists(p):
        abort(404)
    return send_file(p, as_attachment=True, download_name=f"screening_report_{bid}.html")


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Send a JSON object"), 400
    try:
        df = pd.DataFrame([{k.lower(): v for k, v in data.items()}])
        out = predict_dataframe(df).iloc[0]
    except Exception as e:
        return jsonify(error=str(e)), 400
    return jsonify(risk=out["risk"], probability=float(out["probability"]),
                   confidence=float(out["confidence"]), model=BEST)


@app.route("/health")
def health():
    return jsonify(status="ok", model=BEST)


if __name__ == "__main__":
    # debug=False: never run the Werkzeug debugger on a reachable address
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
