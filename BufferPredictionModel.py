"""
Buffer Prediction Model using Random Forest
--------------------------------------------------
This script trains a Random Forest classifier to predict the recommended buffer (in mm) for a component based on its features. It loads data, preprocesses it, trains the model, evaluates performance, saves the model, and demonstrates a sample prediction.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
import joblib

# =========================
# 1. Load the dataset
# =========================
df = pd.read_csv("catia_ai_clash_dataset_100.csv")  # Load data from CSV file

# =========================
# 2. Prepare features and target
# =========================
# Drop columns not used for prediction
X = df.drop(columns=["component_id", "recommended_buffer_mm"])
# Target variable: recommended buffer size (classification: 5, 10, 15 mm)
y = df["recommended_buffer_mm"]

# =========================
# 3. Identify feature types
# =========================
numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()  # e.g., volume, mass
categorical_features = X.select_dtypes(include=["object", "bool"]).columns.tolist()  # e.g., material, is_moving_part

# =========================
# 4. Build preprocessing pipeline
# =========================
# Numeric features are passed through unchanged; categorical features are one-hot encoded
preprocessor = ColumnTransformer([
    ("num", "passthrough", numeric_features),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
])

# =========================
# 5. Build the classification pipeline
# =========================
clf_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(n_estimators=100, random_state=42))
])

# =========================
# 6. Split data and train model
# =========================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)  # 80% train, 20% test
clf_pipeline.fit(X_train, y_train)  # Train the model

# =========================
# 7. Evaluate model performance
# =========================
y_pred = clf_pipeline.predict(X_test)
print("Classification Report:\n")
print(classification_report(y_test, y_pred))  # Shows precision, recall, f1-score for each class

# =========================
# 8. Save the trained model
# =========================
joblib.dump(clf_pipeline, "buffer_predictor_model.pkl")  # Save model to file

# =========================
# 9. Predict buffer for a new component (example)
# =========================
# Example: Replace values below with real component data as needed
new_component = pd.DataFrame([{
    "volume_mm3": 28000,
    "surface_area_mm2": 41000,
    "bounding_box_x_mm": 85.0,
    "bounding_box_y_mm": 90.0,
    "bounding_box_z_mm": 70.0,
    "mass_kg": 2.8,
    "material": "Steel",
    "is_moving_part": True,
    "neighbor_count": 6,
    "function_zone": "Enclosure",
    "safety_critical": False,
    "maintenance_required": False,
    "clash_severity": "None"
}])

buffer_prediction = clf_pipeline.predict(new_component)
print(f"Predicted Buffer (mm): {buffer_prediction[0]}")  # Output the predicted buffer size
