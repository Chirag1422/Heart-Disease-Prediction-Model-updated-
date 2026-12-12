from pathlib import Path
import pandas as pd
from flask import Flask, render_template, request
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "dataset.csv"

app = Flask(__name__)

FEATURES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalch", "exang", "oldpeak", "slope", "ca", "thal"
]
NUMERIC = ["age", "trestbps", "chol", "thalch", "oldpeak", "ca"]
CATEGORICAL = [c for c in FEATURES if c not in NUMERIC]

df = pd.read_csv(DATA_PATH)
df["target"] = (df["num"] > 0).astype(int)
X = df[FEATURES]
y = df["target"]

numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])
preprocessor = ColumnTransformer([
    ("numeric", numeric_pipe, NUMERIC),
    ("categorical", categorical_pipe, CATEGORICAL)
])
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(n_estimators=200, random_state=42,
                                          class_weight="balanced"))
])
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
model.fit(X_train, y_train)
test_accuracy = accuracy_score(y_test, model.predict(X_test))

OPTIONS = {
    col: sorted(df[col].dropna().astype(str).unique().tolist())
    for col in CATEGORICAL
}
RANGES = {
    col: {
        "min": float(df[col].min()),
        "max": float(df[col].max()),
        "default": float(df[col].median())
    } for col in NUMERIC
}

@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    probability = None
    error = None
    if request.method == "POST":
        try:
            values = {}
            for col in NUMERIC:
                values[col] = float(request.form[col])
            for col in CATEGORICAL:
                values[col] = request.form[col]
            row = pd.DataFrame([values], columns=FEATURES)
            prediction = int(model.predict(row)[0])
            probability = float(model.predict_proba(row)[0][1]) * 100
            result = "Higher model-estimated likelihood" if prediction == 1 else "Lower model-estimated likelihood"
        except (ValueError, KeyError):
            error = "Please check all fields and enter valid values."
    return render_template(
        "index.html", options=OPTIONS, ranges=RANGES, result=result,
        probability=probability, error=error, accuracy=test_accuracy * 100
    )

if __name__ == "__main__":
    app.run(debug=True)
