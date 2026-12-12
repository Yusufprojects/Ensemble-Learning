from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score,classification_report
from sklearn.model_selection import GridSearchCV,StratifiedKFold


data = load_breast_cancer()
X = data.data
y = data.target

param_grid = {'n_estimators':[100,200],
              'learning_rate':[0.1,0.2],
              'max_depth':[5,6],
              'subsample':[0.5,0.6],
              'colsample_bytree':[0.8,1.0],
              }

skf = StratifiedKFold(n_splits=5,shuffle=True,random_state=42)

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=0,stratify=y)

boost = XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    subsample=0.8,
    reg_alpha=0.1,
    reg_lambda=0.1,
    colsample_bytree=0.8,
)

grid = GridSearchCV(
    estimator=boost,
    param_grid=param_grid,
    scoring='accuracy',
    cv=skf,
    n_jobs=-1,
)

grid.fit(X_train,y_train)
y_pred = grid.predict(X_test)
print(classification_report(y_test,y_pred))
print(accuracy_score(y_test,y_pred))
print(grid.best_params_)
print(grid.best_score_)
