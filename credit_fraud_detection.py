import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    ConfusionMatrixDisplay
)
from imblearn.over_sampling import SMOTE

import warnings
warnings.filterwarnings("ignore")

# ── 2. LOAD DATASET ───────────────────────────────────────────────────────────
# Download from Kaggle: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
# Place creditcard.csv in the same folder as this script

print("=" * 55)
print("  CREDIT CARD FRAUD DETECTION")
print("=" * 55)

df = pd.read_csv("creditcard.csv")

print(f"\n✅ Dataset loaded: {df.shape[0]:,} rows, {df.shape[1]} columns")
print(f"\nFirst 5 rows:\n{df.head()}")
print(f"\nData Types:\n{df.dtypes}")
print(f"\nMissing Values:\n{df.isnull().sum().sum()} total missing values")

# ── 3. EDA - EXPLORATORY DATA ANALYSIS ───────────────────────────────────────

# 3a. Class distribution
print("\n── Class Distribution ──")
fraud_count = df['Class'].value_counts()
print(fraud_count)
fraud_pct = df['Class'].value_counts(normalize=True) * 100
print(f"\nFraud: {fraud_pct[1]:.4f}%  |  Legit: {fraud_pct[0]:.4f}%")

# 3b. Plot class distribution
plt.figure(figsize=(6, 4))
ax = sns.countplot(x='Class', data=df, palette=['#2ecc71', '#e74c3c'])
ax.set_xticklabels(['Legitimate (0)', 'Fraud (1)'])
ax.set_title('Class Distribution: Fraud vs Legitimate', fontsize=13, fontweight='bold')
for p in ax.patches:
    ax.annotate(f'{int(p.get_height()):,}', 
                (p.get_x() + p.get_width() / 2., p.get_height()),
                ha='center', va='bottom', fontsize=11)
plt.tight_layout()
plt.savefig("plot_1_class_distribution.png", dpi=150)
plt.show()
print("📊 Saved: plot_1_class_distribution.png")

# 3c. Transaction Amount distribution
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
df[df['Class'] == 0]['Amount'].plot(kind='hist', bins=50, ax=axes[0], 
                                     color='#2ecc71', alpha=0.7, edgecolor='white')
axes[0].set_title('Amount Distribution - Legitimate', fontweight='bold')
axes[0].set_xlabel('Amount ($)')

df[df['Class'] == 1]['Amount'].plot(kind='hist', bins=50, ax=axes[1], 
                                     color='#e74c3c', alpha=0.7, edgecolor='white')
axes[1].set_title('Amount Distribution - Fraud', fontweight='bold')
axes[1].set_xlabel('Amount ($)')
plt.tight_layout()
plt.savefig("plot_2_amount_distribution.png", dpi=150)
plt.show()
print("📊 Saved: plot_2_amount_distribution.png")

# 3d. Correlation Heatmap (subset of features)
plt.figure(figsize=(12, 8))
corr = df[['V1','V2','V3','V4','V5','V14','V17','V20','Amount','Class']].corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdYlGn', linewidths=0.5, 
            center=0, square=True)
plt.title('Feature Correlation Heatmap', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig("plot_3_correlation_heatmap.png", dpi=150)
plt.show()
print("📊 Saved: plot_3_correlation_heatmap.png")

# ── 4. PREPROCESSING ─────────────────────────────────────────────────────────

# Scale 'Amount' and 'Time' (V1-V28 are already PCA-transformed)
scaler = StandardScaler()
df['Amount_scaled'] = scaler.fit_transform(df[['Amount']])
df['Time_scaled']   = scaler.fit_transform(df[['Time']])

# Drop original Amount and Time
df_clean = df.drop(columns=['Amount', 'Time'])

# Features & Target
X = df_clean.drop('Class', axis=1)
y = df_clean['Class']

print(f"\n✅ Features shape: {X.shape}")
print(f"✅ Target shape  : {y.shape}")

# ── 5. SPLIT DATA ─────────────────────────────────────────────────────────────

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n── Train/Test Split ──")
print(f"Training set : {X_train.shape[0]:,} samples")
print(f"Test set     : {X_test.shape[0]:,} samples")

# ── 6. HANDLE CLASS IMBALANCE WITH SMOTE ─────────────────────────────────────

print("\n── Applying SMOTE to balance classes ──")
smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
print(f"After SMOTE - Training set: {X_train_sm.shape[0]:,} samples")
print(f"Class counts after SMOTE:\n{pd.Series(y_train_sm).value_counts()}")

# ── 7. MODEL TRAINING ─────────────────────────────────────────────────────────

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest"       : RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
}

results = {}

for name, model in models.items():
    print(f"\n{'='*50}")
    print(f"  Training: {name}")
    print(f"{'='*50}")
    
    model.fit(X_train_sm, y_train_sm)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    auc = roc_auc_score(y_test, y_prob)
    results[name] = {
        "model" : model,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "auc"   : auc
    }
    
    print(f"\nClassification Report:\n{classification_report(y_test, y_pred, target_names=['Legit','Fraud'])}")
    print(f"ROC-AUC Score: {auc:.4f}")

# ── 8. VISUALIZATIONS - CONFUSION MATRIX ─────────────────────────────────────

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, (name, res) in zip(axes, results.items()):
    cm = confusion_matrix(y_test, res['y_pred'])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Legit','Fraud'])
    disp.plot(ax=ax, colorbar=False, cmap='Blues')
    ax.set_title(f'{name}\nConfusion Matrix', fontweight='bold')
plt.tight_layout()
plt.savefig("plot_4_confusion_matrices.png", dpi=150)
plt.show()
print("📊 Saved: plot_4_confusion_matrices.png")

# ── 9. ROC CURVE COMPARISON ───────────────────────────────────────────────────

plt.figure(figsize=(8, 6))
colors = ['#3498db', '#e74c3c']
for (name, res), color in zip(results.items(), colors):
    fpr, tpr, _ = roc_curve(y_test, res['y_prob'])
    plt.plot(fpr, tpr, label=f"{name} (AUC = {res['auc']:.4f})", color=color, lw=2)

plt.plot([0, 1], [0, 1], 'k--', lw=1, label='Random Classifier')
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curve Comparison', fontsize=13, fontweight='bold')
plt.legend(loc='lower right')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("plot_5_roc_curves.png", dpi=150)
plt.show()
print("📊 Saved: plot_5_roc_curves.png")

# ── 10. FEATURE IMPORTANCE (Random Forest) ───────────────────────────────────

rf_model = results["Random Forest"]["model"]
importances = pd.Series(rf_model.feature_importances_, index=X.columns)
top_features = importances.sort_values(ascending=False).head(15)

plt.figure(figsize=(10, 6))
top_features.plot(kind='barh', color='#3498db', edgecolor='white')
plt.gca().invert_yaxis()
plt.title('Top 15 Feature Importances (Random Forest)', fontsize=13, fontweight='bold')
plt.xlabel('Importance Score')
plt.tight_layout()
plt.savefig("plot_6_feature_importance.png", dpi=150)
plt.show()
print("📊 Saved: plot_6_feature_importance.png")

# ── 11. SUMMARY ───────────────────────────────────────────────────────────────

print("\n" + "="*55)
print("  FINAL RESULTS SUMMARY")
print("="*55)
for name, res in results.items():
    print(f"\n{name}")
    print(f"  ROC-AUC  : {res['auc']:.4f}")
    report = classification_report(y_test, res['y_pred'], 
                                    target_names=['Legit','Fraud'], output_dict=True)
    print(f"  Precision (Fraud): {report['Fraud']['precision']:.4f}")
    print(f"  Recall    (Fraud): {report['Fraud']['recall']:.4f}")
    print(f"  F1-Score  (Fraud): {report['Fraud']['f1-score']:.4f}")

print("\n✅ Project complete! All plots saved to current directory.")
print("   Check plot_1 through plot_6 for your visualizations.\n")