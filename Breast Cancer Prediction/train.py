# train.py

import pandas as pd
import joblib

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

print("="*60)
print("BREAST CANCER DETECTION MODEL TRAINING")
print("="*60)

# -----------------------------------------------------
# Load Dataset
# -----------------------------------------------------

data = load_breast_cancer()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

print("\nDataset Loaded Successfully")
print("Samples :", X.shape[0])
print("Features:", X.shape[1])

# -----------------------------------------------------
# Train Test Split
# -----------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -----------------------------------------------------
# Feature Scaling
# -----------------------------------------------------

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

joblib.dump(scaler, "scaler.pkl")

print("\nScaler Saved")

# -----------------------------------------------------
# Models
# -----------------------------------------------------

models = {

    "Logistic Regression": LogisticRegression(max_iter=500),

    "KNN": KNeighborsClassifier(n_neighbors=5),

    "Support Vector Machine": SVC(probability=True),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    )

}

best_model = None
best_accuracy = 0
best_name = ""

print("\nTraining Models...\n")

for name, model in models.items():

    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    acc = accuracy_score(y_test, pred)

    print(f"{name:25} Accuracy : {acc:.4f}")

    if acc > best_accuracy:
        best_accuracy = acc
        best_model = model
        best_name = name

# -----------------------------------------------------
# Save Best Model
# -----------------------------------------------------

joblib.dump(best_model, "best_model.pkl")

print("\n--------------------------------------------")
print("Best Model :", best_name)
print("Accuracy   :", round(best_accuracy*100,2),"%")
print("--------------------------------------------")

print("\nModel Saved as best_model.pkl")
print("Training Completed Successfully")