import pandas as pd
from sklearn.datasets import load_breast_cancer

# Load the dataset
cancer = load_breast_cancer()

# Display the first five rows
data = pd.DataFrame(cancer.data, columns=cancer.feature_names)

print(data.head())
print("\nDATASET SHAPE:")
print(data.shape)

print("\nNUMBER OF FEATURES:")
print(len(data.columns))

print("\nCOLUMN NAMES:")
print(data.columns.tolist())
# Add the target labels
data["diagnosis"] = cancer.target

# Convert numerical labels into names
data["diagnosis"] = data["diagnosis"].map({
    0: "Malignant",
    1: "Benign"
})

# Display diagnosis information
print("\nDIAGNOSIS OF FIRST 10 SAMPLES:")
print(data[["diagnosis"]].head(10))

# Count each category
print("\nDIAGNOSIS COUNT:")
print(data["diagnosis"].value_counts())
import matplotlib.pyplot as plt

# Count the diagnosis categories
diagnosis_counts = data["diagnosis"].value_counts()

# Create a bar chart
diagnosis_counts.plot(kind="bar")

plt.title("Distribution of Breast Cancer Diagnosis")
plt.xlabel("Diagnosis")
plt.ylabel("Number of Samples")

plt.xticks(rotation=0)
plt.tight_layout()
plt.show()
# Compare average measurements for each diagnosis

print("\nAVERAGE FEATURE VALUES BY DIAGNOSIS:")

print(
    data.groupby("diagnosis")[
        ["mean radius", "mean texture", "mean perimeter", "mean area"]
    ].mean().round(2)
)
# Check for missing values

print("\nMISSING VALUES IN EACH COLUMN:")
print(data.isnull().sum())

print("\nTOTAL MISSING VALUES:")
print(data.isnull().sum().sum())
# Separate features and target

X = data.drop("diagnosis", axis=1)
y = data["diagnosis"]

# Display the shapes

print("\n========== CHECKING X AND Y ==========")

print("X shape:", X.shape)
print("y shape:", y.shape)

print("First 5 X rows:")
print(X.head())

print("First 5 y values:")
print(y.head())
from sklearn.model_selection import train_test_split

# Split the dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTRAINING DATA:")
print(X_train.shape)

print("\nTESTING DATA:")
print(X_test.shape)

print("\nTRAINING LABELS:")
print(y_train.shape)

print("\nTESTING LABELS:")
print(y_test.shape)
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nSCALED TRAINING DATA:")
print(X_train_scaled.shape)

print("\nSCALED TESTING DATA:")
print(X_test_scaled.shape)
from sklearn.linear_model import LogisticRegression

# Create the Logistic Regression model
model = LogisticRegression(max_iter=10000)

# Train the model
model.fit(X_train_scaled, y_train)

print("\nMODEL TRAINED SUCCESSFULLY!")
# Make predictions using test data

y_pred = model.predict(X_test_scaled)

print("\nFIRST 10 PREDICTIONS:")
print(y_pred[:10])

print("\nACTUAL DIAGNOSIS:")
print(y_test.iloc[:10].values)
from sklearn.metrics import accuracy_score

# Calculate model accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL ACCURACY:")
print(accuracy * 100, "%")
from sklearn.metrics import classification_report

print("\nCLASSIFICATION REPORT:")
print(classification_report(y_test, y_pred))

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

cm = confusion_matrix(y_test, y_pred, labels=["Benign", "Malignant"])

print("\nCONFUSION MATRIX:")
print(cm)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Benign", "Malignant"]
)

display.plot(cmap="Blues")
plt.title("Confusion Matrix - Breast Cancer Classification")
plt.tight_layout()
plt.show()

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Create Random Forest model
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train the model
rf_model.fit(X_train, y_train)

# Make predictions
rf_pred = rf_model.predict(X_test)

# Calculate accuracy
rf_accuracy = accuracy_score(y_test, rf_pred)

print("\nRANDOM FOREST MODEL RESULTS:")
print("Accuracy:", rf_accuracy * 100, "%")

print("\nCLASSIFICATION REPORT:")
print(classification_report(y_test, rf_pred))

# Compare model accuracy

lr_accuracy = accuracy_score(y_test, y_pred)
rf_accuracy = accuracy_score(y_test, rf_pred)

models = ["Logistic Regression", "Random Forest"]
accuracies = [lr_accuracy * 100, rf_accuracy * 100]

plt.figure(figsize=(8, 5))
plt.bar(models, accuracies)

plt.title("Machine Learning Model Accuracy Comparison")
plt.xlabel("Models")
plt.ylabel("Accuracy (%)")
plt.ylim(90, 100)

for i, value in enumerate(accuracies):
    plt.text(i, value + 0.2, f"{value:.2f}%", ha="center")

plt.tight_layout()
plt.show()

# Feature Importance using Random Forest

import pandas as pd

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf_model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTOP 10 IMPORTANT FEATURES:")
print(feature_importance.head(10))

# Plot top 10 features
plt.figure(figsize=(10, 6))

plt.barh(
    feature_importance.head(10)["Feature"][::-1],
    feature_importance.head(10)["Importance"][::-1]
)

plt.title("Top 10 Important Features - Random Forest")
plt.xlabel("Feature Importance")
plt.ylabel("Breast Cancer Features")
plt.tight_layout()
plt.show()

import joblib

# Save the trained Random Forest model
joblib.dump(rf_model, "breast_cancer_model.pkl")

# Save the feature names
joblib.dump(list(X.columns), "feature_names.pkl")

print("\nMODEL SAVED SUCCESSFULLY!")
print("Saved: breast_cancer_model.pkl")
print("Saved: feature_names.pkl")


