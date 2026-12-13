"""
train_model.py
--------------
Lung Cancer Risk Prediction  (Random Forest vs XGBoost, leak-free SMOTE)

Run:   python train_model.py
Out :  models/*.joblib, models/metrics.json, outputs/figures/*.png

Key design decision (LEAK-FREE VALIDATION)
    StandardScaler -> SMOTE -> classifier are chained in an
    imblearn.pipeline.Pipeline. During cross-validation the pipeline is
    re-fitted from scratch on each training fold, so the scaler statistics
    and the synthetic SMOTE samples are produced ONLY from that fold's
    training rows. The validation fold is never resampled.
"""
import argparse
import json
import os
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, auc, confusion_matrix, f1_score,
                             make_scorer, precision_score, recall_score,
                             roc_auc_score, roc_curve, classification_report)
from sklearn.model_selection import (StratifiedKFold, cross_validate,
                                     learning_curve, train_test_split)
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

import features as F

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
sns.set_theme(style="whitegrid", font="DejaVu Sans")
C_NO, C_YES = "#4C9F70", "#D1495B"          # NO cancer = green, YES = red
C_RF, C_XGB = "#2E5E8C", "#E08E45"


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def savefig(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  saved", os.path.basename(path))


def build_pipelines():
    """StandardScaler -> SMOTE -> classifier, exactly as specified."""
    rf = Pipeline([
        ("scaler", StandardScaler()),
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("clf", RandomForestClassifier(
            n_estimators=300, max_depth=12, min_samples_split=5,
            min_samples_leaf=3, class_weight="balanced", max_features="sqrt",
            random_state=RANDOM_STATE, n_jobs=-1)),
    ])
    xgb = Pipeline([
        ("scaler", StandardScaler()),
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("clf", XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8,
            colsample_bytree=0.8, eval_metric="logloss",
            random_state=RANDOM_STATE, n_jobs=-1)),
    ])
    return {"Random Forest": rf, "XGBoost": xgb}


def specificity(y_true, y_pred):
    return recall_score(y_true, y_pred, pos_label=0)


SCORING = {
    "accuracy": "accuracy", "precision": "precision", "recall": "recall",
    "f1": "f1", "roc_auc": "roc_auc",
    "specificity": make_scorer(specificity),
}


def cv_summary(res):
    out = {}
    for k in SCORING:
        v = res[f"test_{k}"]
        out[k] = {"mean": float(v.mean()), "std": float(v.std()),
                  "folds": [float(x) for x in v]}
    out["train_f1_mean"] = float(res["train_f1"].mean())
    return out


# ----------------------------------------------------------------------------
# EDA
# ----------------------------------------------------------------------------
def make_eda(df, figdir):
    lab = df[F.TARGET].map({0: "NO", 1: "YES"})
    n = len(df)

    # 1. target distribution
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    cnt = df[F.TARGET].value_counts().sort_index()
    ax[0].pie(cnt.values, labels=["NO", "YES"], colors=[C_NO, C_YES],
              autopct=lambda p: f"{p:.1f}%\n({int(round(p*n/100))})",
              startangle=90, wedgeprops=dict(edgecolor="white", linewidth=2))
    ax[0].set_title("Target distribution (pie)")
    b = ax[1].bar(["NO", "YES"], cnt.values, color=[C_NO, C_YES])
    ax[1].bar_label(b, padding=3)
    ax[1].set_ylabel("Patients"); ax[1].set_title("Target distribution (bar)")
    savefig(fig, f"{figdir}/fig01_target_distribution.png")

    # 2. age
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    for v, c, l in [(0, C_NO, "NO"), (1, C_YES, "YES")]:
        ax[0].hist(df.loc[df[F.TARGET] == v, "age"], bins=15, alpha=.65,
                   color=c, label=l, edgecolor="white")
    ax[0].set_xlabel("Age (years)"); ax[0].set_ylabel("Patients")
    ax[0].set_title("Age distribution"); ax[0].legend(title="Lung cancer")
    sns.boxplot(x=lab, y=df["age"], order=["NO", "YES"],
                palette=[C_NO, C_YES], ax=ax[1])
    ax[1].set_xlabel("Lung cancer"); ax[1].set_ylabel("Age (years)")
    ax[1].set_title("Age by cancer status")
    savefig(fig, f"{figdir}/fig02_age_distribution.png")

    # 3. correlation heatmap
    cols = F.RAW_FEATURES + [F.TARGET]
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(10, 8.2))
    sns.heatmap(corr, cmap="RdBu_r", center=0, annot=True, fmt=".2f",
                annot_kws={"size": 7}, linewidths=.4, ax=ax,
                cbar_kws={"shrink": .8})
    ax.set_title("Correlation heatmap (raw features + target)")
    savefig(fig, f"{figdir}/fig03_correlation_heatmap.png")

    # 4. risk-factor correlation with target
    c = df[F.RAW_FEATURES + F.ENGINEERED_FEATURES].corrwith(df[F.TARGET]).sort_values()
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(c.index, c.values, color=[(C_YES if v > 0 else C_NO) for v in c.values])
    ax.axvline(0, color="k", lw=.8)
    ax.set_xlabel("Pearson correlation with LUNG_CANCER")
    ax.set_title("Risk-factor correlation with target")
    savefig(fig, f"{figdir}/fig04_risk_factor_correlation.png")

    # helper: % YES per class
    def prevalence(cols_, title, name, figsize=(9, 4.5)):
        rows = []
        for cname in cols_:
            for v, l in [(0, "NO cancer"), (1, "Cancer")]:
                rows.append({"feature": cname.replace("_", " "),
                             "group": l,
                             "pct": 100 * df.loc[df[F.TARGET] == v, cname].mean()})
        d = pd.DataFrame(rows)
        fig, ax = plt.subplots(figsize=figsize)
        sns.barplot(data=d, x="feature", y="pct", hue="group",
                    palette=[C_NO, C_YES], ax=ax)
        ax.set_ylabel("% answering YES"); ax.set_xlabel("")
        ax.set_title(title); ax.set_ylim(0, 100)
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
        ax.legend(title="")
        savefig(fig, f"{figdir}/{name}")

    # 5. smoking / yellow fingers
    prevalence(["smoking", "yellow_fingers"],
               "Smoking and yellow fingers by cancer status",
               "fig05_smoking_yellow_fingers.png", (6.5, 4.5))
    # 6. respiratory / other symptoms
    prevalence(["coughing", "shortness_of_breath", "wheezing", "chest_pain",
                "swallowing_difficulty", "fatigue"],
               "Symptom prevalence by cancer status",
               "fig06_symptom_analysis.png", (10, 4.5))

    # 7. gender
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    g = df.assign(gender_l=df["gender"].map({0: "Male", 1: "Female"}),
                  status=lab)
    sns.countplot(data=g, x="gender_l", hue="status", hue_order=["NO", "YES"],
                  palette=[C_NO, C_YES], ax=ax[0])
    ax[0].set_xlabel(""); ax[0].set_title("Patients by gender")
    rate = g.groupby("gender_l")[F.TARGET].mean() * 100
    b = ax[1].bar(rate.index, rate.values, color=[C_RF, C_XGB])
    ax[1].bar_label(b, fmt="%.1f%%", padding=3)
    ax[1].set_ylim(0, 100); ax[1].set_ylabel("Cancer rate (%)")
    ax[1].set_title("Cancer rate by gender")
    savefig(fig, f"{figdir}/fig07_gender_analysis.png")

    # 8. total risk score distribution
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    for v, c_, l in [(0, C_NO, "NO"), (1, C_YES, "YES")]:
        ax[0].hist(df.loc[df[F.TARGET] == v, "total_risk_score"], bins=15,
                   alpha=.65, color=c_, label=l, edgecolor="white")
    ax[0].set_xlabel("total_risk_score"); ax[0].set_ylabel("Patients")
    ax[0].set_title("Total risk score distribution"); ax[0].legend(title="Lung cancer")
    sns.boxplot(x=lab, y=df["total_risk_score"], order=["NO", "YES"],
                palette=[C_NO, C_YES], ax=ax[1])
    ax[1].set_xlabel("Lung cancer"); ax[1].set_title("Total risk score by status")
    savefig(fig, f"{figdir}/fig08_risk_score_distribution.png")

    # 9. engineered feature profile
    eng = ["smoking_risk", "lifestyle_risk", "respiratory_risk",
           "psychological_risk", "physical_risk", "age_risk"]
    m = df.groupby(F.TARGET)[eng].mean().T
    m.columns = ["NO cancer", "Cancer"]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    m.plot(kind="bar", ax=ax, color=[C_NO, C_YES], edgecolor="white")
    ax.set_ylabel("Mean score"); ax.set_title("Engineered risk features by status")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    savefig(fig, f"{figdir}/fig09_engineered_features.png")

    # 10. lifestyle / background factors
    prevalence(["alcohol_consuming", "anxiety", "peer_pressure",
                "chronic_disease", "allergy"],
               "Lifestyle and background factors by cancer status",
               "fig10_lifestyle_factors.png", (9, 4.5))

    # 11. cancer rate by age band
    bands = pd.cut(df["age"], [0, 39, 49, 59, 69, 120],
                   labels=["<40", "40-49", "50-59", "60-69", "70+"])
    r = df.groupby(bands, observed=True)[F.TARGET].agg(["mean", "size"])
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    b = ax.bar(r.index.astype(str), r["mean"] * 100, color=C_RF)
    for rect, nn in zip(b, r["size"]):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.5,
                f"n={nn}", ha="center", fontsize=9)
    ax.set_ylim(0, 112); ax.set_ylabel("Cancer rate (%)"); ax.set_xlabel("Age band")
    ax.set_title("Cancer rate by age band")
    savefig(fig, f"{figdir}/fig11_age_band_rate.png")

    # 12. smoking x respiratory risk heatmap (cancer rate)
    ct = df.pivot_table(index="smoking_risk", columns="respiratory_risk",
                        values=F.TARGET, aggfunc="mean") * 100
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    sns.heatmap(ct, annot=True, fmt=".0f", cmap="Reds", vmin=0, vmax=100,
                cbar_kws={"label": "Cancer rate (%)"}, ax=ax)
    ax.set_title("Cancer rate: smoking_risk vs respiratory_risk")
    savefig(fig, f"{figdir}/fig12_risk_interaction_heatmap.png")


# ----------------------------------------------------------------------------
# diagrams (flowchart + architecture)
# ----------------------------------------------------------------------------
def box(ax, x, y, w, h, text, fc, ec="#1f2d3d", fs=9, bold=False):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x - w/2, y - h/2), w, h,
                 boxstyle="round,pad=0.02,rounding_size=0.08",
                 fc=fc, ec=ec, lw=1.4))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, x1, y1, x2, y2, text=None):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color="#1f2d3d", lw=1.5))
    if text:
        ax.text((x1+x2)/2 + .1, (y1+y2)/2, text, fontsize=8, color="#555")


def make_diagrams(figdir):
    # --- flowchart ---------------------------------------------------------
    steps = [
        ("Load survey_lung_cancer.csv\n(309 x 16)", "#DCEBFA"),
        ("Standardise names, handle missing,\nencode Gender / target", "#DCEBFA"),
        ("Engineer 7 clinical risk features", "#E3F3E6"),
        ("EDA: 12 charts", "#E3F3E6"),
        ("Stratified 80/20 split\n(247 train / 62 test)", "#FFF1D6"),
        ("Pipeline: StandardScaler -> SMOTE -> Classifier\n(RF and XGBoost)", "#FFF1D6"),
        ("5-fold stratified CV\n(SMOTE inside every fold)", "#F9E0E3"),
        ("Evaluate on held-out test set\nAcc / P / R / F1 / ROC-AUC / CM", "#F9E0E3"),
        ("Select best model, save\nscaler + model (joblib)", "#EADCF5"),
        ("Deploy Flask app:\nsingle + batch prediction + HTML report", "#EADCF5"),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 11))
    ax.set_xlim(0, 10); ax.set_ylim(0, 22); ax.axis("off")
    ys = np.linspace(20.8, 1.2, len(steps) + 1)
    box(ax, 5, 21.5, 2.6, 0.9, "START", "#BFE3C6", bold=True, fs=10)
    ys = np.linspace(19.8, 1.9, len(steps))
    arrow(ax, 5, 21.05, 5, ys[0] + .55)
    for i, ((t, c), y) in enumerate(zip(steps, ys)):
        box(ax, 5, y, 7.2, 1.25, t, c, fs=9.5)
        if i < len(steps) - 1:
            arrow(ax, 5, y - .65, 5, ys[i+1] + .65)
    box(ax, 5, 0.55, 2.6, 0.8, "END", "#F4B6BE", bold=True, fs=10)
    arrow(ax, 5, ys[-1] - .65, 5, .95)
    savefig(fig, f"{figdir}/fig13_flowchart.png")

    # --- architecture ------------------------------------------------------
    fig, ax = plt.subplots(figsize=(11, 6.2))
    ax.set_xlim(0, 22); ax.set_ylim(0, 12); ax.axis("off")
    ax.text(5.2, 11.4, "TRAINING (offline)", fontsize=11, fontweight="bold", color=C_RF)
    ax.text(16.7, 11.4, "DEPLOYMENT (online)", fontsize=11, fontweight="bold", color=C_XGB)
    ax.plot([11, 11], [.5, 11.7], ls="--", color="#999")
    box(ax, 2.6, 9.6, 4.4, 1.3, "Survey data\nCSV (309 rows)", "#DCEBFA")
    box(ax, 8.2, 9.6, 4.4, 1.3, "Preprocessing +\nfeature engineering\n(features.py)", "#E3F3E6")
    box(ax, 8.2, 6.6, 4.4, 1.3, "Stratified split\n80% train / 20% test", "#FFF1D6")
    box(ax, 2.6, 6.6, 4.4, 1.5, "imblearn Pipeline\nScaler -> SMOTE -> RF / XGB", "#FFF1D6")
    box(ax, 2.6, 3.6, 4.4, 1.3, "Stratified 5-fold CV\n(leak-free)", "#F9E0E3")
    box(ax, 8.2, 3.6, 4.4, 1.3, "Evaluation +\nfigures / metrics.json", "#F9E0E3")
    box(ax, 5.4, 0.9, 6.8, 1.1, "Model store: scaler.joblib, model.joblib", "#EADCF5")
    for (a, b_) in [((4.8, 9.6), (6.0, 9.6)), ((8.2, 8.95), (8.2, 7.4))]:
        arrow(ax, *a, *b_)
    arrow(ax, 6.0, 6.6, 4.8, 6.6)
    arrow(ax, 2.6, 5.85, 2.6, 4.25)
    arrow(ax, 4.8, 3.6, 6.0, 3.6)
    arrow(ax, 8.2, 2.95, 7.2, 1.45)
    box(ax, 16.7, 9.6, 6.4, 1.3, "User (browser)\nform / CSV upload", "#DCEBFA")
    box(ax, 16.7, 7.0, 6.4, 1.5, "Flask routes\n/predict  /batch  /report  /api/predict", "#FFF1D6")
    box(ax, 16.7, 4.4, 6.4, 1.5, "Validation -> features.py\n-> scaler.transform -> model.predict_proba", "#E3F3E6")
    box(ax, 16.7, 1.6, 6.4, 1.4, "Result: High / Low risk + confidence\nHTML report / CSV download", "#F9E0E3")
    arrow(ax, 16.7, 8.95, 16.7, 7.75)
    arrow(ax, 16.7, 6.25, 16.7, 5.15)
    arrow(ax, 16.7, 3.65, 16.7, 2.3)
    arrow(ax, 8.8, 0.9, 13.5, 4.1)
    savefig(fig, f"{figdir}/fig14_architecture.png")


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main(args):
    figdir, moddir = args.fig_dir, args.model_dir
    os.makedirs(figdir, exist_ok=True); os.makedirs(moddir, exist_ok=True)
    M = {}   # metrics dictionary -> metrics.json

    # 1. load -----------------------------------------------------------------
    raw = pd.read_csv(args.data)
    M["raw_shape"] = list(raw.shape)
    M["raw_missing_total"] = int(raw.isna().sum().sum())
    M["raw_duplicates"] = int(raw.duplicated().sum())
    df = F.prepare_dataframe(raw)
    vc = df[F.TARGET].value_counts()
    M["n_yes"], M["n_no"] = int(vc[1]), int(vc[0])
    print(f"Loaded {raw.shape}, YES={M['n_yes']} NO={M['n_no']}, "
          f"missing={M['raw_missing_total']}, duplicates={M['raw_duplicates']}")
    M["age_median_yes"] = float(df.loc[df[F.TARGET] == 1, "age"].median())
    M["age_median_no"] = float(df.loc[df[F.TARGET] == 0, "age"].median())
    M["age_mean_yes"] = float(df.loc[df[F.TARGET] == 1, "age"].mean())
    M["age_mean_no"] = float(df.loc[df[F.TARGET] == 0, "age"].mean())
    M["gender_rate"] = {k: float(v) for k, v in
                        (df.groupby("gender")[F.TARGET].mean()).items()}
    M["gender_counts"] = {int(k): int(v) for k, v in df["gender"].value_counts().items()}
    M["corr_with_target"] = {k: float(v) for k, v in
        df[F.RAW_FEATURES + F.ENGINEERED_FEATURES].corrwith(df[F.TARGET]).items()}
    M["prevalence_yes"] = {c: float(df.loc[df[F.TARGET] == 1, c].mean())
                           for c in F.BINARY_FEATURES}
    M["prevalence_no"] = {c: float(df.loc[df[F.TARGET] == 0, c].mean())
                          for c in F.BINARY_FEATURES}
    M["descriptive_age"] = df["age"].describe().to_dict()
    M["eng_mean_by_class"] = df.groupby(F.TARGET)[F.ENGINEERED_FEATURES].mean().to_dict()

    # extra descriptive facts used in the report
    bands = pd.cut(df["age"], [0, 39, 49, 59, 69, 120],
                   labels=["<40", "40-49", "50-59", "60-69", "70+"])
    M["age_band"] = {str(k): {"n": int(v["size"]), "rate": float(v["mean"])} for k, v in
                     df.groupby(bands, observed=True)[F.TARGET].agg(["mean", "size"]).iterrows()}
    grp = df.groupby(F.RAW_FEATURES)[F.TARGET].agg(["nunique", "size"])
    M["conflicts"] = {"unique_patterns": int(len(grp)),
                      "mixed_label_patterns": int((grp["nunique"] > 1).sum()),
                      "rows_in_mixed_patterns": int(grp.loc[grp["nunique"] > 1, "size"].sum())}
    import sys, sklearn, xgboost, imblearn, flask
    M["versions"] = {"Python": sys.version.split()[0], "NumPy": np.__version__,
                     "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
                     "imbalanced-learn": imblearn.__version__, "XGBoost": xgboost.__version__,
                     "Flask": flask.__version__, "Matplotlib": matplotlib.__version__,
                     "Seaborn": sns.__version__, "Joblib": joblib.__version__}

    # 2. EDA + diagrams ---------------------------------------------------------
    print("EDA figures ..."); make_eda(df, figdir)
    print("Diagrams ...");    make_diagrams(figdir)

    # 3. split ----------------------------------------------------------------
    X, y = df[F.MODEL_FEATURES], df[F.TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
    M["split"] = {"train": len(X_tr), "test": len(X_te),
                  "train_yes": int(y_tr.sum()), "test_yes": int(y_te.sum()),
                  "test_no": int((1 - y_te).sum())}
    M["majority_baseline_test_acc"] = float(max(y_te.mean(), 1 - y_te.mean()))
    print("Split:", M["split"])

    # 4. train + evaluate -----------------------------------------------------
    pipes = build_pipelines()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    res, probs, preds = {}, {}, {}
    M["models"] = {}
    for name, pipe in pipes.items():
        print(f"\n=== {name} ===")
        pipe.fit(X_tr, y_tr)
        p = pipe.predict_proba(X_te)[:, 1]
        yp = (p >= 0.5).astype(int)
        probs[name], preds[name] = p, yp
        ptr = pipe.predict(X_tr)
        cm = confusion_matrix(y_te, yp)
        tn, fp, fn, tp = cm.ravel()
        m = {
            "accuracy": accuracy_score(y_te, yp),
            "precision": precision_score(y_te, yp),
            "recall": recall_score(y_te, yp),
            "f1": f1_score(y_te, yp),
            "roc_auc": roc_auc_score(y_te, p),
            "specificity": tn / (tn + fp),
            "train_accuracy": accuracy_score(y_tr, ptr),
            "train_f1": f1_score(y_tr, ptr),
            "confusion_matrix": cm.tolist(),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "report": classification_report(y_te, yp, target_names=["NO", "YES"],
                                            output_dict=True),
        }
        # 5-fold stratified CV on the FULL dataset, SMOTE inside each fold
        cvres = cross_validate(pipe, X, y, cv=skf, scoring=SCORING,
                               return_train_score=True, n_jobs=1)
        m["cv"] = cv_summary(cvres)
        M["models"][name] = {k: (float(v) if isinstance(v, (np.floating,)) else v)
                             for k, v in m.items()}
        print({k: round(v, 4) for k, v in m.items()
               if isinstance(v, float)})
        print("CV F1: %.4f +- %.4f" % (m["cv"]["f1"]["mean"], m["cv"]["f1"]["std"]))
        res[name] = m

    # model selection uses CROSS-VALIDATED F1 (not the test set)
    best = max(res, key=lambda k: res[k]["cv"]["f1"]["mean"])
    M["best_model"] = best
    print("\nBest model:", best)

    # 5. leakage demonstration -------------------------------------------------
    print("\nLeakage demonstration (SMOTE BEFORE the split) ...")
    sc = StandardScaler().fit(X)
    Xs = sc.transform(X)
    X_leak, y_leak = SMOTE(random_state=RANDOM_STATE).fit_resample(Xs, y)
    rf_plain = RandomForestClassifier(
        n_estimators=300, max_depth=12, min_samples_split=5, min_samples_leaf=3,
        class_weight="balanced", max_features="sqrt",
        random_state=RANDOM_STATE, n_jobs=-1)
    leak = cross_validate(rf_plain, X_leak, y_leak, cv=skf,
                          scoring={"accuracy": "accuracy", "f1": "f1",
                                   "specificity": make_scorer(specificity)})
    M["leakage_demo"] = {
        "leaky": {k: float(leak[f"test_{k}"].mean()) for k in ["accuracy", "f1", "specificity"]},
        "leak_free": {k: M["models"]["Random Forest"]["cv"][k]["mean"]
                      for k in ["accuracy", "f1", "specificity"]},
        "n_after_smote": int(len(y_leak)),
    }
    print(M["leakage_demo"])

    # 6. sensitivity: remove duplicate rows -----------------------------------
    print("\nDe-duplication sensitivity ...")
    dd = df.drop_duplicates()
    Xd, yd = dd[F.MODEL_FEATURES], dd[F.TARGET]
    M["dedup"] = {"n": int(len(dd)), "n_yes": int(yd.sum()), "n_no": int((1 - yd).sum())}
    for name, pipe in build_pipelines().items():
        r = cross_validate(pipe, Xd, yd, cv=skf, scoring=SCORING, n_jobs=1)
        M["dedup"][name] = {k: {"mean": float(r[f"test_{k}"].mean()),
                                "std": float(r[f"test_{k}"].std())} for k in SCORING}
        print(name, {k: round(v["mean"], 4) for k, v in M["dedup"][name].items()})

    # 6b. repeated stratified hold-out (30 different 80/20 splits) -------------
    # The single test set has only 8 "NO" patients, so one patient = 1.6 pp
    # of accuracy. Repeating the split shows how much the headline number moves.
    print("\nRepeated hold-out over 30 random splits ...")
    rep = {n: {"accuracy": [], "f1": [], "roc_auc": [], "specificity": []} for n in pipes}
    for seed in range(30):
        a, b_, c, d = train_test_split(X, y, test_size=0.20, stratify=y, random_state=seed)
        for n, pipe in build_pipelines().items():
            pipe.fit(a, c)
            pr = pipe.predict_proba(b_)[:, 1]; yh = (pr >= .5).astype(int)
            rep[n]["accuracy"].append(accuracy_score(d, yh))
            rep[n]["f1"].append(f1_score(d, yh))
            rep[n]["roc_auc"].append(roc_auc_score(d, pr))
            rep[n]["specificity"].append(specificity(d, yh))
    M["repeated_holdout"] = {}
    for n in rep:
        acc = np.array(rep[n]["accuracy"])
        M["repeated_holdout"][n] = {
            k: {"mean": float(np.mean(v)), "std": float(np.std(v)),
                "min": float(np.min(v)), "max": float(np.max(v))}
            for k, v in rep[n].items()}
        M["repeated_holdout"][n]["share_acc_ge_95"] = float((acc >= .95).mean())
        M["repeated_holdout"][n]["raw_accuracy"] = [float(v) for v in acc]
        print(n, {k: round(v["mean"], 4) for k, v in M["repeated_holdout"][n].items() if isinstance(v, dict)},
              "share>=95%:", M["repeated_holdout"][n]["share_acc_ge_95"])

    # 7. figures ----------------------------------------------------------------
    print("\nEvaluation figures ...")
    # accuracy comparison
    names = list(res)
    cols = [C_RF, C_XGB]
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    b = ax.bar(names, [res[n]["accuracy"] * 100 for n in names], color=cols)
    ax.bar_label(b, fmt="%.2f%%", padding=3)
    ax.axhline(95, color="k", ls="--", lw=1); ax.text(1.45, 95.4, "95% target", ha="right", fontsize=8)
    ax.axhline(100 * M["majority_baseline_test_acc"], color="gray", ls=":", lw=1)
    ax.text(1.45, 100 * M["majority_baseline_test_acc"] - 2.2, "majority-class baseline",
            ha="right", fontsize=8, color="gray")
    ax.set_ylim(70, 105); ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Accuracy comparison (held-out test set)")
    savefig(fig, f"{figdir}/fig15_accuracy_comparison.png")

    # precision / recall / f1 / auc
    metrics_ = ["precision", "recall", "f1", "roc_auc", "specificity"]
    x = np.arange(len(metrics_)); w = .36
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for i, n in enumerate(names):
        vals = [res[n][k] for k in metrics_]
        bb = ax.bar(x + (i - .5) * w, vals, w, label=n, color=cols[i])
        ax.bar_label(bb, fmt="%.3f", padding=2, fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(["Precision", "Recall", "F1-score", "ROC-AUC", "Specificity"])
    ax.set_ylim(0, 1.12); ax.set_title("Precision / Recall / F1 / ROC-AUC / Specificity (test set)")
    ax.legend(loc="lower right")
    savefig(fig, f"{figdir}/fig16_precision_recall_f1.png")

    # ROC
    fig, ax = plt.subplots(figsize=(6, 5.4))
    for i, n in enumerate(names):
        fpr, tpr, _ = roc_curve(y_te, probs[n])
        ax.plot(fpr, tpr, color=cols[i], lw=2.2, label=f"{n} (AUC = {auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves (test set)"); ax.legend(loc="lower right")
    savefig(fig, f"{figdir}/fig17_roc_curves.png")

    # confusion matrices (one figure per model)
    for i, n in enumerate(names):
        fig, ax = plt.subplots(figsize=(4.8, 4.2))
        sns.heatmap(res[n]["confusion_matrix"], annot=True, fmt="d", cmap="Blues",
                    cbar=False, xticklabels=["NO", "YES"], yticklabels=["NO", "YES"],
                    annot_kws={"size": 16}, ax=ax)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        ax.set_title(f"Confusion matrix - {n}")
        savefig(fig, f"{figdir}/fig18_confusion_{'rf' if i == 0 else 'xgb'}.png")

    # learning curves
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    M["learning_curve"] = {}
    for ax, (n, pipe), c in zip(axes, build_pipelines().items(), cols):
        sizes, trs, vas = learning_curve(
            pipe, X, y, cv=skf, scoring="f1", n_jobs=1,
            train_sizes=np.linspace(0.2, 1.0, 6), random_state=RANDOM_STATE)
        ax.plot(sizes, trs.mean(1), "o-", color=c, label="Training F1")
        ax.fill_between(sizes, trs.mean(1) - trs.std(1), trs.mean(1) + trs.std(1), color=c, alpha=.15)
        ax.plot(sizes, vas.mean(1), "s--", color="#444", label="CV validation F1")
        ax.fill_between(sizes, vas.mean(1) - vas.std(1), vas.mean(1) + vas.std(1), color="#444", alpha=.12)
        ax.set_title(f"Learning curve - {n}"); ax.set_xlabel("Training samples")
        ax.set_ylim(0.8, 1.02); ax.legend(loc="lower right")
        M["learning_curve"][n] = {"sizes": [int(s) for s in sizes],
                                  "train": [float(v) for v in trs.mean(1)],
                                  "val": [float(v) for v in vas.mean(1)]}
    axes[0].set_ylabel("F1-score")
    savefig(fig, f"{figdir}/fig19_learning_curves.png")

    # training vs validation loss (XGBoost, leak-free hold-out of the TRAIN set)
    Xa, Xv, ya, yv = train_test_split(X_tr, y_tr, test_size=0.2, stratify=y_tr,
                                      random_state=RANDOM_STATE)
    sc2 = StandardScaler().fit(Xa)
    Xa_s, ya_s = SMOTE(random_state=RANDOM_STATE).fit_resample(sc2.transform(Xa), ya)
    xg = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=.8,
                       colsample_bytree=.8, eval_metric="logloss",
                       random_state=RANDOM_STATE, n_jobs=-1)
    xg.fit(Xa_s, ya_s, eval_set=[(Xa_s, ya_s), (sc2.transform(Xv), yv)], verbose=False)
    ev = xg.evals_result()
    tl, vl = ev["validation_0"]["logloss"], ev["validation_1"]["logloss"]
    M["xgb_loss"] = {"train_final": tl[-1], "val_final": vl[-1],
                     "val_min": float(min(vl)), "val_min_iter": int(np.argmin(vl)) + 1}
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.plot(range(1, len(tl) + 1), tl, color=C_XGB, lw=2, label="Training loss")
    ax.plot(range(1, len(vl) + 1), vl, color="#444", lw=2, label="Validation loss")
    ax.set_xlabel("Boosting round"); ax.set_ylabel("Log-loss")
    ax.set_title("XGBoost training vs validation loss"); ax.legend()
    savefig(fig, f"{figdir}/fig20_loss_curve.png")

    # feature importance (top 15)
    fi = {}
    for n, c in zip(names, cols):
        imp = pd.Series(pipes[n].named_steps["clf"].feature_importances_, index=F.MODEL_FEATURES)
        imp = imp / imp.sum()
        fi[n] = imp.sort_values(ascending=False)
    M["feature_importance"] = {n: {k: float(v) for k, v in s.items()} for n, s in fi.items()}
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for ax, n, c in zip(axes, names, cols):
        t = fi[n].head(15)[::-1]
        ax.barh([i.replace("_", " ") for i in t.index], t.values, color=c)
        ax.set_title(f"Top 15 features - {n}"); ax.set_xlabel("Relative importance")
    savefig(fig, f"{figdir}/fig21_feature_importance.png")

    # CV per-fold + leak comparison
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    data = []
    for n in names:
        for v in res[n]["cv"]["f1"]["folds"]:
            data.append({"model": n, "F1": v})
    sns.boxplot(data=pd.DataFrame(data), x="model", y="F1", palette=cols, ax=ax[0], width=.45)
    sns.stripplot(data=pd.DataFrame(data), x="model", y="F1", color="k", size=5, ax=ax[0])
    ax[0].set_title("Leak-free 5-fold stratified CV: F1 per fold"); ax[0].set_xlabel("")
    L = M["leakage_demo"]
    mm = ["accuracy", "f1", "specificity"]
    xx = np.arange(3)
    b1 = ax[1].bar(xx - .18, [L["leaky"][k] for k in mm], .36, color="#B04A4A", label="SMOTE before split (leaky)")
    b2 = ax[1].bar(xx + .18, [L["leak_free"][k] for k in mm], .36, color="#3E7D5A", label="SMOTE inside fold (leak-free)")
    ax[1].bar_label(b1, fmt="%.3f", fontsize=8, padding=2); ax[1].bar_label(b2, fmt="%.3f", fontsize=8, padding=2)
    ax[1].set_xticks(xx); ax[1].set_xticklabels(["Accuracy", "F1", "Specificity"])
    ax[1].set_ylim(0, 1.18); ax[1].legend(loc="lower center", fontsize=8)
    ax[1].set_title("Effect of SMOTE placement (Random Forest, CV)")
    savefig(fig, f"{figdir}/fig22_cv_and_leakage.png")

    # repeated hold-out distribution
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    dd_ = pd.DataFrame([{"model": n, "accuracy": v * 100}
                        for n in names for v in M["repeated_holdout"][n]["raw_accuracy"]])
    sns.boxplot(data=dd_, x="model", y="accuracy", palette=cols, width=.45, ax=ax)
    sns.stripplot(data=dd_, x="model", y="accuracy", color="k", size=4, alpha=.6, ax=ax)
    ax.axhline(95, color="k", ls="--", lw=1); ax.text(1.45, 95.3, "95% target", ha="right", fontsize=8)
    ax.set_ylabel("Test accuracy (%)"); ax.set_xlabel("")
    ax.set_title("Test accuracy over 30 random stratified splits")
    savefig(fig, f"{figdir}/fig23_repeated_holdout.png")

    # 8. persist --------------------------------------------------------------
    for n in names:
        tag = "rf" if n == "Random Forest" else "xgb"
        joblib.dump(pipes[n], f"{moddir}/pipeline_{tag}.joblib")
    best_pipe = pipes[best]
    joblib.dump(best_pipe.named_steps["scaler"], f"{moddir}/scaler.joblib")
    joblib.dump(best_pipe.named_steps["clf"], f"{moddir}/model.joblib")
    json.dump({"best_model": best, "features": F.MODEL_FEATURES,
               "random_state": RANDOM_STATE}, open(f"{moddir}/model_info.json", "w"), indent=2)
    json.dump(M, open(f"{moddir}/metrics.json", "w"), indent=2, default=float)
    print("\nSaved models and metrics ->", moddir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/survey_lung_cancer.csv")
    ap.add_argument("--fig-dir", default="outputs/figures")
    ap.add_argument("--model-dir", default="models")
    main(ap.parse_args())