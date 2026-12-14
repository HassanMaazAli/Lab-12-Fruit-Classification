
import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# 1. Create the dataset
df = pd.DataFrame({
    "sweetness": [2, 3, 3, 4, 4, 5, 3, 4, 6, 7, 7, 8,
                  8, 9, 6, 7, 5, 6, 7, 8, 8, 9, 7, 6],

    "sourness": [9, 8, 7, 8, 7, 6, 9, 6, 3, 2, 3, 2,
                 1, 1, 4, 3, 4, 3, 2, 3, 2, 1, 4, 2],

    "weight_g": [85, 90, 100, 110, 95, 105, 115, 120,
                 140, 150, 155, 160, 170, 180, 135, 145,
                 170, 190, 200, 210, 220, 230, 195, 185],

    "fruit": ["Lemon"] * 8 + ["Orange"] * 8 + ["Apple"] * 8
})

# 2. Separate features and target
X = df[["sweetness", "sourness", "weight_g"]]
y = df["fruit"]

# 3. Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# 4. Create and train Decision Tree
model = DecisionTreeClassifier(
    max_depth=3,
    random_state=42
)

model.fit(X_train, y_train)

# 5. Make predictions
y_pred = model.predict(X_test)

# 6. Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Fruit Classification Model")
print("--------------------------")
print("Test Accuracy:", round(accuracy * 100, 2), "%")

# 7. Display confusion matrix
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=["Apple", "Lemon", "Orange"]
)

print("\nConfusion Matrix")
print("Class Order: Apple, Lemon, Orange")
print(cm)

# 8. Create model folder
os.makedirs("model", exist_ok=True)

# 9. Save model and accuracy
joblib.dump(
    {
        "model": model,
        "accuracy": accuracy
    },
    "model/model.joblib"
)

print("\nModel saved successfully in model/model.joblib")
