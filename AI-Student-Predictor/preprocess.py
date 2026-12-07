
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor


# Load dataset
data = pd.read_csv("data/student-mat.csv", sep=";")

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
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_columns),
    ("cat", categorical_pipeline, categorical_columns)
])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Fit only on training data
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)


# Train Linear Regression model
model = LinearRegression()

model.fit(X_train_processed, y_train)

# Make predictions
predictions = model.predict(X_test_processed)

# Evaluate model
mae = mean_absolute_error(y_test, predictions)
rmse = mean_squared_error(y_test, predictions) ** 0.5
r2 = r2_score(y_test, predictions)

print("\nLINEAR REGRESSION RESULTS")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 2))


# Train Random Forest model
rf_model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

rf_model.fit(X_train_processed, y_train)

# Make predictions
rf_predictions = rf_model.predict(X_test_processed)

# Evaluate Random Forest
rf_mae = mean_absolute_error(y_test, rf_predictions)
rf_rmse = mean_squared_error(y_test, rf_predictions) ** 0.5
rf_r2 = r2_score(y_test, rf_predictions)

print("\nRANDOM FOREST RESULTS")
print("MAE:", round(rf_mae, 2))
print("RMSE:", round(rf_rmse, 2))
print("R2 Score:", round(rf_r2, 2))

# Save preprocessing pipeline
joblib.dump(preprocessor, "models/preprocessor.pkl")

# Save trained model
joblib.dump(rf_model, "models/student_model.pkl")

print("\nModel and preprocessor saved successfully!")


print("\nTraining data shape:", X_train_processed.shape)
print("Testing data shape:", X_test_processed.shape)
print("Preprocessing completed successfully!")
