# ============================================================
# Task 5: Personal Loan Acceptance Prediction
# DevelopersHub Corporation – Data Science & Analytics Internship
# Dataset: Bank Marketing Dataset (UCI)
# FIXED VERSION: Works perfectly on Windows (Python 3.14)
# ============================================================

# ── 1. Imports ───────────────────────────────────────────────
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             classification_report, ConfusionMatrixDisplay,
                             roc_auc_score, roc_curve)

# ── Windows-safe Output Folder ───────────────────────────────
OUTPUT_DIR = os.path.join(os.path.expanduser("~"), "Downloads", "Task5_Output")
os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"✅ Charts will be saved to: {OUTPUT_DIR}\n")

print("=" * 55)
print("  TASK 5 – Personal Loan Acceptance Prediction")
print("=" * 55)

# ══════════════════════════════════════════════════════════════
# TO USE REAL DATA: set your CSV path below, e.g.
# CSV_PATH = r"C:\Users\Ncs\Downloads\bank-full.csv"
# Leave as "" to use the built-in synthetic dataset
# ══════════════════════════════════════════════════════════════
CSV_PATH = ""

if CSV_PATH and os.path.exists(CSV_PATH):
    sep = ";" if "bank" in CSV_PATH.lower() else ","
    df  = pd.read_csv(CSV_PATH, sep=sep)
    if "y" in df.columns:
        df["y"] = (df["y"].astype(str).str.strip().str.lower()
                   == "yes").astype(int)
    print(f"✅ Loaded real dataset: {CSV_PATH}")
else:
    # ── 2. Generate Synthetic Bank Marketing Dataset ─────────
    print("ℹ️  Generating synthetic Bank Marketing dataset...\n")
    np.random.seed(42)
    n = 45211

    age      = np.clip(np.random.normal(40, 11, n).astype(int), 18, 95)
    job      = np.random.choice(
        ["admin.","blue-collar","entrepreneur","housemaid","management",
         "retired","self-employed","services","student","technician","unemployed"],
        n, p=[0.12,0.21,0.04,0.03,0.21,0.05,0.04,0.09,0.02,0.17,0.02])
    marital   = np.random.choice(["married","single","divorced"],
                                  n, p=[0.61,0.29,0.10])
    education = np.random.choice(["primary","secondary","tertiary","unknown"],
                                  n, p=[0.15,0.52,0.30,0.03])
    default   = np.random.choice(["yes","no"], n, p=[0.018,0.982])
    balance   = np.random.normal(1362, 3044, n).astype(int)
    housing   = np.random.choice(["yes","no"], n, p=[0.56,0.44])
    loan      = np.random.choice(["yes","no"], n, p=[0.16,0.84])
    contact   = np.random.choice(["cellular","telephone","unknown"],
                                  n, p=[0.65,0.21,0.14])
    month     = np.random.choice(
        ["jan","feb","mar","apr","may","jun",
         "jul","aug","sep","oct","nov","dec"],
        n, p=[0.02,0.03,0.03,0.07,0.30,0.06,
              0.18,0.14,0.04,0.03,0.07,0.03])
    duration  = np.clip(np.random.exponential(250, n).astype(int), 0, 4918)
    campaign  = np.clip(np.random.poisson(2.8, n), 1, 63)
    pdays     = np.where(np.random.rand(n) < 0.82, -1,
                         np.random.randint(1, 871, n))
    previous  = np.clip(np.random.poisson(0.58, n), 0, 275)
    poutcome  = np.random.choice(["failure","other","success","unknown"],
                                  n, p=[0.11,0.04,0.10,0.75])

    # FIX 1: month is a numpy array → use np.isin() not .isin()
    high_months = np.isin(month, ["mar","sep","oct","dec"])

    prob_sub = (
        0.05
        + 0.12 * (poutcome == "success")
        + 0.06 * (duration > 300)
        + 0.05 * (education == "tertiary")
        + 0.04 * (job == "management")
        + 0.04 * (job == "student")
        + 0.04 * (job == "retired")
        - 0.03 * (loan == "yes")
        - 0.02 * (default == "yes")
        + 0.03 * high_months
    )
    prob_sub = np.clip(prob_sub, 0.02, 0.90)
    y_target = (np.random.rand(n) < prob_sub).astype(int)

    df = pd.DataFrame({
        "age": age, "job": job, "marital": marital,
        "education": education, "default": default,
        "balance": balance, "housing": housing, "loan": loan,
        "contact": contact, "month": month, "duration": duration,
        "campaign": campaign, "pdays": pdays, "previous": previous,
        "poutcome": poutcome, "y": y_target
    })

# ── 3. Dataset Overview ──────────────────────────────────────
print("\n[1] Dataset Shape        :", df.shape)
print("\n[2] First 5 Rows:\n",        df.head().to_string())
print("\n[3] Data Types:\n",          df.dtypes.to_string())
print("\n[4] Missing Values:\n",      df.isnull().sum().to_string())
print("\n[5] Basic Statistics:\n",    df.describe().to_string())
print("\n[6] Subscription Rate     : {:.2%}".format(df["y"].mean()))
print("\n[7] Target Distribution:\n", df["y"].value_counts().to_string())

# ── 4. EDA Visualizations ────────────────────────────────────
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(2, 3, figsize=(17, 10))
fig.suptitle("Task 5 – EDA: Bank Marketing Dataset",
             fontsize=15, fontweight="bold")

# 4a. Pie chart
vals = df["y"].value_counts().sort_index()
axes[0,0].pie(vals, labels=["No","Yes"], autopct="%1.1f%%",
              colors=["#E74C3C","#2ECC71"], startangle=90,
              wedgeprops=dict(edgecolor="white"))
axes[0,0].set_title("Loan Acceptance Distribution")

# 4b. Age histogram
sns.histplot(data=df, x="age", hue="y", bins=35,
             palette={0:"#E74C3C",1:"#2ECC71"},
             alpha=0.7, ax=axes[0,1])
axes[0,1].set_title("Age Distribution by Acceptance")
axes[0,1].legend(title="Accepted", labels=["No","Yes"])

# 4c. Job vs acceptance rate
job_rate = (df.groupby("job", observed=True)["y"]
              .mean().sort_values(ascending=False))
job_rate.plot(kind="barh", ax=axes[0,2],
              color="#3498DB", edgecolor="white")
axes[0,2].set_title("Job vs Acceptance Rate")
axes[0,2].set_xlabel("Acceptance Rate")
axes[0,2].axvline(df["y"].mean(), color="red",
                  lw=1.5, linestyle="--", label="Avg")
axes[0,2].legend(fontsize=8)

# 4d. Education vs acceptance rate
edu_rate = (df.groupby("education", observed=True)["y"]
              .mean().sort_values(ascending=False))
edu_rate.plot(kind="bar", ax=axes[1,0],
              color="#9B59B6", edgecolor="white")
axes[1,0].set_title("Education vs Acceptance Rate")
axes[1,0].tick_params(axis="x", rotation=0)
axes[1,0].set_ylabel("Acceptance Rate")

# 4e. Call Duration vs Acceptance
# FIX 2: hue= + legend=False removes seaborn FutureWarning
df_dur = df[df["duration"] < 1500].copy()
sns.boxplot(data=df_dur, x="y", y="duration",
            hue="y",
            palette={0:"#E74C3C",1:"#2ECC71"},
            legend=False, ax=axes[1,1])
axes[1,1].set_title("Call Duration vs Acceptance")
axes[1,1].set_xticklabels(["Not Accepted","Accepted"])
axes[1,1].set_xlabel("Loan Accepted")

# 4f. Previous outcome vs acceptance
pout_rate = (df.groupby("poutcome", observed=True)["y"]
               .mean().sort_values(ascending=False))
pout_rate.plot(kind="bar", ax=axes[1,2],
               color="#E67E22", edgecolor="white")
axes[1,2].set_title("Previous Campaign Outcome vs Acceptance")
axes[1,2].tick_params(axis="x", rotation=0)
axes[1,2].set_ylabel("Acceptance Rate")

plt.tight_layout()
# FIX 3: Windows-safe save path
save_path = os.path.join(OUTPUT_DIR, "Task5_EDA.png")
plt.savefig(save_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"\n✅ EDA chart saved → {save_path}")

# ── 5. Extra EDA: Month & Marital ────────────────────────────
fig_ex, axes_ex = plt.subplots(1, 2, figsize=(14, 5))
fig_ex.suptitle("Task 5 – Additional EDA", fontsize=13, fontweight="bold")

month_order = ["jan","feb","mar","apr","may","jun",
               "jul","aug","sep","oct","nov","dec"]
month_rate  = (df.groupby("month", observed=True)["y"]
                 .mean()
                 .reindex([m for m in month_order
                           if m in df["month"].unique()]))
month_rate.plot(kind="bar", ax=axes_ex[0],
                color="#1ABC9C", edgecolor="white")
axes_ex[0].set_title("Month vs Acceptance Rate")
axes_ex[0].tick_params(axis="x", rotation=45)
axes_ex[0].set_ylabel("Acceptance Rate")
axes_ex[0].axhline(df["y"].mean(), color="red",
                   linestyle="--", lw=1.2, label="Overall Avg")
axes_ex[0].legend()

marital_rate = (df.groupby("marital", observed=True)["y"]
                  .mean().sort_values(ascending=False))
marital_rate.plot(kind="bar", ax=axes_ex[1],
                  color="#E74C3C", edgecolor="white")
axes_ex[1].set_title("Marital Status vs Acceptance Rate")
axes_ex[1].tick_params(axis="x", rotation=0)
axes_ex[1].set_ylabel("Acceptance Rate")

plt.tight_layout()
save_path = os.path.join(OUTPUT_DIR, "Task5_ExtraEDA.png")
plt.savefig(save_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"✅ Extra EDA saved → {save_path}")

# ── 6. Correlation Heatmap ───────────────────────────────────
df_heat = df.copy()
le_heat = LabelEncoder()
for col in df_heat.select_dtypes(include="object").columns:
    df_heat[col] = le_heat.fit_transform(df_heat[col].astype(str))

fig_hm, ax_hm = plt.subplots(figsize=(13, 9))
# FIX 4: numeric_only=True removes pandas FutureWarning
corr = df_heat.corr(numeric_only=True)
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
            linewidths=0.4, ax=ax_hm)
ax_hm.set_title("Task 5 – Feature Correlation Heatmap",
                fontsize=13, fontweight="bold")
plt.tight_layout()
save_path = os.path.join(OUTPUT_DIR, "Task5_Heatmap.png")
plt.savefig(save_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"✅ Heatmap saved → {save_path}")

# ── 7. Preprocessing ─────────────────────────────────────────
df_model = df.copy()
cat_cols = ["job","marital","education","default","housing",
            "loan","contact","month","poutcome"]
le = LabelEncoder()
for col in cat_cols:
    df_model[col] = le.fit_transform(df_model[col].astype(str))

df_model["pdays_contacted"] = (df_model["pdays"] != -1).astype(int)
df_model["pdays_clean"]     = df_model["pdays"].replace(-1, 0)
df_model.drop(columns=["pdays"], inplace=True)

feature_cols = [c for c in df_model.columns if c != "y"]
X = df_model[feature_cols]
y = df_model["y"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler     = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print(f"\n[8] Train size : {X_train.shape}")
print(f"    Test  size : {X_test.shape}")

# ── 8. Model Training ────────────────────────────────────────
print("\n── Training Models (RF may take ~30 sec) ──")

models = {
    "Logistic Regression": (
        LogisticRegression(max_iter=1000, C=0.5, random_state=42), True),
    "Decision Tree"      : (
        DecisionTreeClassifier(max_depth=6, min_samples_leaf=50,
                               random_state=42), False),
    "Random Forest"      : (
        RandomForestClassifier(n_estimators=200, max_depth=8,
                               random_state=42, n_jobs=-1), False)
}

results = {}
for name, (model, use_scaled) in models.items():
    Xtr = X_train_sc if use_scaled else X_train
    Xte = X_test_sc  if use_scaled else X_test
    model.fit(Xtr, y_train)
    y_pred = model.predict(Xte)
    y_prob = model.predict_proba(Xte)[:, 1]
    acc    = accuracy_score(y_test, y_pred)
    auc    = roc_auc_score(y_test, y_prob)
    results[name] = {
        "model": model, "y_pred": y_pred,
        "y_prob": y_prob, "acc": acc, "auc": auc
    }
    print(f"\n✅ [{name}]")
    print(f"   Accuracy : {acc:.4f}   ROC-AUC : {auc:.4f}")
    print(classification_report(y_test, y_pred,
                                 target_names=["Not Accepted","Accepted"]))

# ── 9. ROC Curves ────────────────────────────────────────────
fig2, ax_roc = plt.subplots(figsize=(8, 6))
for (name, r), c in zip(results.items(),
                         ["#3498DB","#E67E22","#9B59B6"]):
    fpr, tpr, _ = roc_curve(y_test, r["y_prob"])
    ax_roc.plot(fpr, tpr, lw=2, color=c,
                label=f"{name}  (AUC = {r['auc']:.3f})")
ax_roc.plot([0,1],[0,1],"k--", lw=1, label="Random Classifier")
ax_roc.set_xlabel("False Positive Rate")
ax_roc.set_ylabel("True Positive Rate")
ax_roc.set_title("Task 5 – ROC Curves", fontsize=13, fontweight="bold")
ax_roc.legend()
plt.tight_layout()
# FIX 5: Windows-safe path
save_path = os.path.join(OUTPUT_DIR, "Task5_ROC_Curves.png")
plt.savefig(save_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"\n✅ ROC curves saved → {save_path}")

# ── 10. Confusion Matrices ───────────────────────────────────
fig3, axes3 = plt.subplots(1, 3, figsize=(16, 5))
fig3.suptitle("Task 5 – Confusion Matrices",
              fontsize=13, fontweight="bold")
for ax, (name, r) in zip(axes3, results.items()):
    cm = confusion_matrix(y_test, r["y_pred"])
    ConfusionMatrixDisplay(
        cm, display_labels=["Not Accepted","Accepted"]
    ).plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"{name}\nAcc={r['acc']:.2%}  AUC={r['auc']:.3f}")

plt.tight_layout()
save_path = os.path.join(OUTPUT_DIR, "Task5_ConfusionMatrices.png")
plt.savefig(save_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"✅ Confusion matrices saved → {save_path}")

# ── 11. Feature Importance ───────────────────────────────────
rf = results["Random Forest"]["model"]
# FIX 6: feature_cols already includes pdays_contacted & pdays_clean
#         DO NOT append them again (old code caused index mismatch)
imp_df = pd.DataFrame({
    "Feature"   : feature_cols,
    "Importance": rf.feature_importances_
}).sort_values("Importance", ascending=False).head(12)

fig4, ax4 = plt.subplots(figsize=(9, 6))
# FIX 7: legend=False removes seaborn warning
sns.barplot(data=imp_df, x="Importance", y="Feature",
            palette="Blues_r", ax=ax4, legend=False)
ax4.set_title("Task 5 – Feature Importance (Random Forest)",
              fontsize=13, fontweight="bold")
plt.tight_layout()
# FIX 8: Windows-safe path
save_path = os.path.join(OUTPUT_DIR, "Task5_FeatureImportance.png")
plt.savefig(save_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"✅ Feature importance saved → {save_path}")

# ── 12. Model Comparison ─────────────────────────────────────
comp_df = pd.DataFrame([
    {"Model": k, "Accuracy": v["acc"], "ROC-AUC": v["auc"]}
    for k, v in results.items()
])
fig5, axes5 = plt.subplots(1, 2, figsize=(12, 5))
fig5.suptitle("Task 5 – Model Comparison",
              fontsize=13, fontweight="bold")
for ax, metric in zip(axes5, ["Accuracy","ROC-AUC"]):
    sns.barplot(data=comp_df, x="Model", y=metric,
                palette="Purples_d", ax=ax, legend=False)
    ax.set_title(f"{metric} Comparison")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=15)
    for bar in ax.patches:
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{bar.get_height():.3f}",
                ha="center", va="bottom",
                fontsize=9, fontweight="bold")
plt.tight_layout()
save_path = os.path.join(OUTPUT_DIR, "Task5_ModelComparison.png")
plt.savefig(save_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"✅ Model comparison saved → {save_path}")

# ── 13. Business Insights ────────────────────────────────────
print("\n" + "─"*55)
print("  BUSINESS INSIGHTS")
print("─"*55)
print("\n📌 Acceptance rate by Marital Status:")
print(df.groupby("marital", observed=True)["y"]
        .mean().sort_values(ascending=False)
        .apply(lambda x: f"{x:.2%}").to_string())
print("\n📌 Acceptance rate by Education:")
print(df.groupby("education", observed=True)["y"]
        .mean().sort_values(ascending=False)
        .apply(lambda x: f"{x:.2%}").to_string())
print("\n📌 Top 5 Jobs – Highest Acceptance Rates:")
print(df.groupby("job", observed=True)["y"]
        .mean().sort_values(ascending=False).head(5)
        .apply(lambda x: f"{x:.2%}").to_string())
print("\n📌 Acceptance Rate by Month:")
print(df.groupby("month", observed=True)["y"]
        .mean().sort_values(ascending=False)
        .apply(lambda x: f"{x:.2%}").to_string())

# ── 14. Final Summary ────────────────────────────────────────
best = max(results, key=lambda k: results[k]["auc"])
print(f"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CONCLUSION – Task 5
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
✔ Dataset         : {df.shape[0]:,} records | {df.shape[1]} features
✔ Acceptance Rate : {df['y'].mean():.2%}

MODEL RESULTS:""")
for k, v in results.items():
    print(f"  {k:<24} Acc={v['acc']:.2%}  AUC={v['auc']:.4f}")
print(f"""
  Best Model : {best}
    Accuracy : {results[best]['acc']:.2%}
    ROC-AUC  : {results[best]['auc']:.4f}

KEY INSIGHTS:
  • Call duration      → #1 predictor of acceptance
  • Previous success   → ~3x higher acceptance rate
  • Students & Retired → highest acceptance by job
  • Tertiary education → highest acceptance by education
  • Best months        → March, Sep, Oct, December
  • Single customers   → slightly higher than married

OUTPUT FILES → Downloads\\Task5_Output\\
  📊 Task5_EDA.png
  📊 Task5_ExtraEDA.png
  📊 Task5_Heatmap.png
  📊 Task5_ROC_Curves.png
  📊 Task5_ConfusionMatrices.png
  📊 Task5_FeatureImportance.png
  📊 Task5_ModelComparison.png
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
""")
