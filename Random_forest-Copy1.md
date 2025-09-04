---
jupyter:
  jupytext:
    formats: ipynb,md
    text_representation:
      extension: .md
      format_name: markdown
      format_version: '1.3'
      jupytext_version: 1.15.1
  kernelspec:
    display_name: Python 3 (ipykernel)
    language: python
    name: python3
---

```python
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from IPython.display import display_html,display,HTML
import warnings
pd.set_option('display.max_columns', None)
warnings.filterwarnings("ignore", "is_categorical_dtype")
warnings.filterwarnings('always')
warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.simplefilter(action='ignore', category=UserWarning)


from sklearn.model_selection import train_test_split

from sklearn.model_selection import RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import make_scorer, precision_recall_curve, roc_curve, recall_score, accuracy_score,f1_score,precision_score

import sklearn as sk
from sklearn.model_selection import StratifiedKFold, KFold,RandomizedSearchCV

import nltk
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix, accuracy_score
```

# Random Forest

```python
train = pd.read_csv('train_vocabulario_tf.csv',encoding='utf-8')
test = pd.read_csv('test_vocabulario_tf.csv',encoding='utf-8')
train['sentimiento'] = (train['sentimiento'] =='positivo').astype(int)
ds_x=train.drop(['sentimiento','ID'], axis='columns', inplace=False)
ds_y = train['sentimiento'].copy()

x_train, x_test, y_train, y_test = train_test_split(ds_x, 
                                                    ds_y,
                                                    test_size=0.15,
                                                    random_state=4,
                                                    stratify=train["sentimiento"].values)
```

```python
x_train
```

```python
x_test

```

```python
 rfc = RandomForestClassifier(max_features='sqrt', 
                                 oob_score=True, 
                                 random_state=2, 
                                 n_jobs=-1,
                                 criterion="entropy", 
                                 min_samples_leaf=5,
                                 min_samples_split=5,
                                 n_estimators=50 )

model = make_pipeline(rfc)
model.fit(x_train,y_train);
```

```python
y_pred = model.predict(x_test)

print(f"F1 Score: {f1_score(y_test,y_pred, pos_label= 1)}")
print(f"Accuracy Score: {accuracy_score(y_test,y_pred)}")
print(f"Recall Score: {recall_score(y_test,y_pred, pos_label=1)}")
print(f"Precision Score: {precision_score(y_test,y_pred, pos_label=1)}")

tabla=confusion_matrix(y_test, y_pred)
sns.heatmap(tabla,cmap='GnBu',annot=True,fmt='g')
plt.xlabel('Predicted')
plt.ylabel('True')
```

```python
test_copy = test.drop(['ID'], axis='columns', inplace=False)
test_copy
```

```python
test_copy = test.drop(['ID'], axis='columns', inplace=False)
y_pred = model.predict(test_copy)
prediccion = pd.DataFrame({'ID': test['ID'], 'sentimiento': y_pred.ravel()})


```

```python
def desencodear(pred):
  if pred == 1:
    return "positivo"
  else:
    return "negativo"
prediccion["sentimiento"] = prediccion["sentimiento"].apply(desencodear)
prediccion.to_csv('pred_random_forest_tf.csv', index=False)
```

```python
import joblib
filename = 'Random_forest_tf.sav'
joblib.dump(model, filename)
```

```python
rf = RandomForestClassifier()
param_dist = {
    'n_estimators': list(range(50,100)),
    'max_depth': list(range(10, 50)),
    'min_samples_split': list(range(10, 50)),
    'min_samples_leaf': list(range(20, 60))
}

random_search = RandomizedSearchCV(
    estimator=rf,
    param_distributions=param_dist,
    n_iter=20,
    scoring= make_scorer(f1_score),
    cv=10,
    random_state=42
)

random_search.fit(x_train,y_train)
```

```python
random_search.best_params_
```

```python
random_forest =  rf.set_params(**random_search.best_params_)
random_forest.fit(x_train,y_train)
```

```python
y_pred = random_forest.predict(x_test)

print(f"F1 Score: {f1_score(y_test,y_pred, pos_label= 1)}")
print(f"Accuracy Score: {accuracy_score(y_test,y_pred)}")
print(f"Recall Score: {recall_score(y_test,y_pred, pos_label=1)}")
print(f"Precision Score: {precision_score(y_test,y_pred, pos_label=1)}")

tabla=confusion_matrix(y_test, y_pred)
sns.heatmap(tabla,cmap='GnBu',annot=True,fmt='g')
plt.xlabel('Predicted')
plt.ylabel('True')
```

```python
n=10
params_grid = {
    'criterion': ['gini', 'entropy'],
    'min_samples_leaf': list(range(1, 8)), 
    'min_samples_split': list(range(13, 19)),
    'ccp_alpha': np.linspace(0.0000068, 0.000104, n),
    'max_depth': list(range(15, 23)) 
}
folds=5
kfoldcv = StratifiedKFold(n_splits=folds)

base_tree = sk.ensemble.RandomForestClassifier()
scorer_fn = make_scorer(f1_score)
randomcv = RandomizedSearchCV(estimator=base_tree,
                              param_distributions = params_grid,
                              scoring=scorer_fn,
                              cv=kfoldcv,
                              n_iter=n)

randomcv.fit(x_train,y_train);
```

```python
print(randomcv.best_params_)
print(randomcv.best_score_)
```

```python
arbol_mejores_parametros_RF=sk.ensemble.RandomForestClassifier().set_params(**randomcv.best_params_)
arbol_mejores_parametros_RF_fitteado = arbol_mejores_parametros_RF.fit(X = x_train, y = y_train) 
#Realizamos una predicción sobre el set de test
y_pred = arbol_mejores_parametros_RF_fitteado.predict(x_test)

```

```python
print(f"F1 Score: {f1_score(y_test,y_pred, pos_label= 1)}")
print(f"Accuracy Score: {accuracy_score(y_test,y_pred)}")
print(f"Recall Score: {recall_score(y_test,y_pred, pos_label=1)}")
print(f"Precision Score: {precision_score(y_test,y_pred, pos_label=1)}")

tabla=confusion_matrix(y_test, y_pred)
sns.heatmap(tabla,cmap='GnBu',annot=True,fmt='g')
plt.xlabel('Predicted')
plt.ylabel('True')
```

```python
est_copy = test.drop(['ID'], axis='columns', inplace=False)
y_pred = arbol_mejores_parametros_RF_fitteado.predict(test_copy)
prediccion = pd.DataFrame({'ID': test['ID'], 'sentimiento': y_pred.ravel()})

```

```python

prediccion["sentimiento"] = prediccion["sentimiento"].apply(desencodear)
prediccion.to_csv('pred_random_forest_opt_tf.csv', index=False)
```

```python
import joblib
filename = 'Random_forest_optimizado_tf.sav'
joblib.dump(arbol_mejores_parametros_RF_fitteado, filename)
```
