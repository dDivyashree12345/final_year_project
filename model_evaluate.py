# ================================
# MODEL EVALUATION CODE (IMPROVED)
# ================================

from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# -------------------------------
# 0. Safety Checks
# -------------------------------
assert len(X_test_scaled) == len(y_test), "Mismatch in test data and labels!"

# -------------------------------
# 1. Predictions
# -------------------------------
y_pred = best_svm.predict(X_test_scaled)

# Probability predictions (optional)
y_proba = None
if hasattr(best_svm, "predict_proba"):
    y_proba = best_svm.predict_proba(X_test_scaled)
else:
    print("⚠️ predict_proba not available for this SVM (maybe kernel not 'probability=True')")

# -------------------------------
# 2. Classification Report
# -------------------------------
print("\n===================================")
print("      CLASSIFICATION REPORT")
print("===================================\n")

print(classification_report(y_test, y_pred, target_names=EMOTIONS))

# -------------------------------
# 3. Confusion Matrix
# -------------------------------
cm = confusion_matrix(y_test, y_pred)

print("\n===================================")
print("        CONFUSION MATRIX")
print("===================================\n")
print(cm)

# -------------------------------
# 4. Accuracy (2 Methods)
# -------------------------------
accuracy_manual = np.sum(np.diag(cm)) / np.sum(cm)
accuracy_sklearn = accuracy_score(y_test, y_pred)

print("\n===================================")
print(f"Manual Accuracy     : {accuracy_manual:.4f}")
print(f"Sklearn Accuracy    : {accuracy_sklearn:.4f}")
print("===================================\n")

# -------------------------------
# 5. Confusion Matrix Heatmap
# -------------------------------
plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=EMOTIONS,
    yticklabels=EMOTIONS
)

plt.xlabel('Predicted Label')
plt.ylabel('Actual Label')
plt.title('Confusion Matrix Heatmap')

plt.tight_layout()
plt.show()

# -------------------------------
# 6. Extra: Per-Class Accuracy
# -------------------------------
print("Per-class Accuracy:")
for i in range(len(EMOTIONS)):
    class_acc = cm[i, i] / np.sum(cm[i])
    print(f"{EMOTIONS[i]}: {class_acc:.4f}")