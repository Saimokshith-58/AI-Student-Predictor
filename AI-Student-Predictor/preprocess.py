from pathlib import Path
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent

# Load dataset
data = pd.read_csv(BASE_DIR / "data" / "student-mat.csv", sep=";")

# Remove previous grades
data = data.drop(columns=["G1", "G2"])

# Separate features and target
X = data.drop(columns=["G3"])
y = data["G3"]

# Identify categorical and numerical columns
categorical_columns = X.select_dtypes(include=["str", "object"]).columns
numerical_columns = X.select_dtypes(include=["number"]).columns

print("Categorical columns:", len(categorical_columns))
print("Numerical columns:", len(numerical_columns))

# Preprocessing pipelines
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_columns),
    ("cat", categorical_pipeline, categorical_columns),
])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Fit only on training data
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)


def evaluate(name, model, X_tr, y_tr, X_te, y_te):
    model.fit(X_tr, y_tr)
    preds = model.predict(X_te)
    mae = mean_absolute_error(y_te, preds)
    rmse = mean_squared_error(y_te, preds) ** 0.5
    r2 = r2_score(y_te, preds)
    print(f"{name:28s} | MAE: {mae:.2f} | RMSE: {rmse:.2f} | R2: {r2:.3f}")
    return {"name": name, "model": model, "mae": mae, "rmse": rmse, "r2": r2}


print("\nMODEL COMPARISON (lower MAE/RMSE & higher R2 is better)")
print("-" * 68)

results = [
    evaluate("Linear Regression", LinearRegression(), X_train_processed, y_train, X_test_processed, y_test),
    evaluate("Ridge Regression", Ridge(alpha=10.0), X_train_processed, y_train, X_test_processed, y_test),
    evaluate("Random Forest (Baseline)", RandomForestRegressor(n_estimators=200, random_state=42), X_train_processed, y_train, X_test_processed, y_test),
    evaluate("Gradient Boosting", GradientBoostingRegressor(n_estimators=150, learning_rate=0.05, max_depth=3, random_state=42), X_train_processed, y_train, X_test_processed, y_test),
]

# Hyperparameter tuning for Random Forest
param_grid = {
    "n_estimators": [200, 300],
    "max_depth": [None, 8, 12],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
}

grid_search = GridSearchCV(
    RandomForestRegressor(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1,
)
grid_search.fit(X_train_processed, y_train)
best_rf = grid_search.best_estimator_
print("\nBest Random Forest params:", grid_search.best_params_)
tuned_rf_result = evaluate("Random Forest (Tuned)", best_rf, X_train_processed, y_train, X_test_processed, y_test)
results.append(tuned_rf_result)

# Select best model by lowest RMSE
best_result = min(results, key=lambda r: r["rmse"])
print("-" * 68)
print(f"Selected Best Model: {best_result['name']} (RMSE: {best_result['rmse']:.2f}, R2: {best_result['r2']:.3f})")

# Save preprocessing pipeline and best trained model
models_dir = BASE_DIR / "models"
models_dir.mkdir(exist_ok=True)
joblib.dump(preprocessor, models_dir / "preprocessor.pkl")
joblib.dump(best_result["model"], models_dir / "student_model.pkl")

print("\nModel and preprocessor saved successfully!")
print("Training data shape:", X_train_processed.shape)
print("Testing data shape:", X_test_processed.shape)
