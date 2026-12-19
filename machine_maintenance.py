import pandas as pd

df = pd.read_csv("chocolate_factoryy_dataset.csv")

print(df.head())
print(df.shape)
print(df.isnull().sum())
print(df.columns)
df["Maintenance_Required"] = df["Maintenance_Required"].map({
    "No": 0,
    "Yes": 1
})
print(df["Maintenance_Required"].value_counts())
df = pd.get_dummies(
    df,
    columns=[
        "Machine_ID",
        "Machine_Name",
        "Operation_Criticality",
        "Risk_Level"
    ],
    drop_first=True
)
print(df.head())
X = df.drop("Maintenance_Required", axis=1)
y = df["Maintenance_Required"]
print("Input columns:")
print(X.columns)

print("Output:")
print(y.head())
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(X.dtypes)
X = X.drop("Record_ID", axis=1)
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

print("Model training completed!")
y_pred = model.predict(X_test)

print("Predictions:")
from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)
print("Accuracy percentage:", accuracy * 100, "%")
from sklearn.metrics import accuracy_score

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Predictions:")
print(y_pred)

print("Accuracy:", accuracy)
print("Accuracy Percentage:", accuracy * 100, "%")
from sklearn.metrics import classification_report

print(classification_report(
    y_test,
    y_pred,
    target_names=["No Maintenance", "Maintenance Required"]
))
import pickle

pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(X.columns.tolist(), open("columns.pkl", "wb"))

print("Model saved successfully!")
