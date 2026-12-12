from catboost import CatBoostClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

data = load_breast_cancer()
X = data.data
y = data.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

cb = CatBoostClassifier(
    iterations=200,
    learning_rate=0.1,
    depth=8,
    random_seed=42,
    verbose=0
)

model = cb.fit(X_train, y_train)
y_pred = model.predict(X_test)
print(y_pred)
print(classification_report(y_test, y_pred))
print(accuracy_score(y_test, y_pred))