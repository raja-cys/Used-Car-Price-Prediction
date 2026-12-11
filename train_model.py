
try:
    import joblib
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "joblib is required. Install project dependencies with: "
        "python -m pip install pandas joblib scikit-learn"
    ) from exc

try:
    import pandas as pd
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "pandas is required. Install project dependencies with: "
        "python -m pip install pandas joblib scikit-learn"
    ) from exc

from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Load dataset
df = pd.read_csv(
    "dataset/used_car_dataset_5000_records.csv",
    sep="\t"
)

# Separate input and output
X = df.drop("Selling_Price", axis=1)
y = df["Selling_Price"]

# Find text columns
categorical_columns = X.select_dtypes(
    include=["object", "str"]
).columns.tolist()

# Create encoder
preprocessor = ColumnTransformer(
    transformers=[
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_columns
        )
    ],
    remainder="passthrough"
)

# Convert text into numbers
X_encoded = preprocessor.fit_transform(X)

print("Original Shape:", X.shape)
print("Encoded Shape:", X_encoded.shape)
print("Encoding Completed!")

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded,
    y,
    test_size=0.2,
    random_state=42
)

# Create model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Predict car prices
y_pred = model.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Model Training Completed!")
print("Mean Absolute Error:", mae)
print("R2 Score:", r2)

# Save trained model with compression
joblib.dump(
    model,
    "car_price_model.pkl",
    compress=3
)

# Save preprocessor with compression
joblib.dump(
    preprocessor,
    "preprocessor.pkl",
    compress=3
)

print("Model Saved Successfully!")
