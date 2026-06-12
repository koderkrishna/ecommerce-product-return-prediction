import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# Load Dataset
df = pd.read_csv(
    "data/synthetic_ecommerce_sales_2025.csv"
)

print(df.head())

# Remove IDs
df = df.drop(
    columns=["order_id", "customer_id"]
)

# Encode categorical columns
categorical_cols = [
    "product_category",
    "region",
    "payment_method"
]

le = LabelEncoder()

for col in categorical_cols:
    df[col] = le.fit_transform(df[col])

# Convert date
df["order_date"] = pd.to_datetime(
    df["order_date"]
)

df["year"] = df["order_date"].dt.year
df["month"] = df["order_date"].dt.month

df = df.drop(columns=["order_date"])

# Features and Target
X = df.drop("is_returned", axis=1)

y = df["is_returned"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Models
models = {
    "Logistic Regression":
        LogisticRegression(max_iter=1000),

    "Decision Tree":
        DecisionTreeClassifier(
    class_weight="balanced",
    random_state=42
),

    "Random Forest":
        RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=42
)
}

for name, model in models.items():

    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    print("\n")
    print("=" * 40)
    print(name)
    print("=" * 40)

    print(
        "Accuracy:",
        round(accuracy_score(y_test, pred), 3)
    )

    print(
        "Precision:",
        round(precision_score(y_test, pred), 3)
    )

    print(
        "Recall:",
        round(recall_score(y_test, pred), 3)
    )

    print(
        "F1 Score:",
        round(f1_score(y_test, pred), 3)
    )