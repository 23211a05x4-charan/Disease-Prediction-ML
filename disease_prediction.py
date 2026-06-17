import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# Load dataset
data = pd.read_csv("diabetes.csv")

# Features and target
X = data.drop("Outcome", axis=1)
y = data["Outcome"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# Create model
model = RandomForestClassifier()
# Train model
model.fit(X_train, y_train)

print("Model Trained Successfully")
from sklearn.metrics import accuracy_score

# Predictions on test data
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy * 100, "%")
# Test with sample patient data
sample = pd.DataFrame([[6,148,72,35,0,33.6,0.627,50]],
columns=X.columns)

prediction = model.predict(sample)

if prediction[0] == 1:
    print("Patient has high chance of Diabetes")
else:
    print("Patient is not Diabetic")