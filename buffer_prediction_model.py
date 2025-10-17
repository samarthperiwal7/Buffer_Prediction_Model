import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
import joblib

# Load dataset
df = pd.read_csv("catia_ai_clash_dataset_100.csv")

# Features and target
X = df.drop(columns=["component_id", "recommended_buffer_mm"])
y = df["recommended_buffer_mm"]  # Classification target (5, 10, 15 mm)

# Feature types
numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_features = X.select_dtypes(include=["object", "bool"]).columns.tolist()

# Preprocessing pipeline
preprocessor = ColumnTransformer([
    ("num", "passthrough", numeric_features),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
])

# Classification pipeline using RandomForest
clf_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(n_estimators=100, random_state=42))
])

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
clf_pipeline.fit(X_train, y_train)

# Classification results
y_pred = clf_pipeline.predict(X_test)
print("Classification Report:\n")
print(classification_report(y_test, y_pred))

# Save model
joblib.dump(clf_pipeline, "buffer_predictor_model.pkl")

# Predict a new component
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
print(f"Predicted Buffer (mm): {buffer_prediction[0]}")
