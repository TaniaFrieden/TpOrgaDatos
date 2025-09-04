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
import seaborn as sns
import sklearn as sk
import nltk
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from scipy.stats import uniform, randint
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, recall_score, precision_score, confusion_matrix

from sklearn.model_selection import StratifiedKFold, KFold,RandomizedSearchCV, RepeatedStratifiedKFold
import xgboost as xgb
from sklearn.metrics import make_scorer, f1_score

from sklearn.preprocessing import LabelEncoder
from xgboost.sklearn import XGBClassifier
```

# XG- boost

```python
train = pd.read_csv('train_vocabulario_tf.csv',encoding='utf-8')
test = pd.read_csv('test_vocabulario_tf.csv',encoding='utf-8')
```

```python
train
```

```python
ds_x=train.drop(['sentimiento','ID'], axis='columns', inplace=False)
ds_y = train['sentimiento'].copy()
x_train, x_test, y_train, y_test = train_test_split(ds_x,
                                                    ds_y,
                                                    test_size=0.15,  #proporcion 70/30
                                                    random_state=4, #semilla
                                                    stratify=train["sentimiento"].values)
```

```python
x_train
```

```python
print(y_train)
le = LabelEncoder()
print(le.fit_transform(y_train))
y_train = le.fit_transform(y_train)

```

## Modelo base

```python
xgb_base = xgb.XGBClassifier(random_state=0, n_estimators=100)
xgb_base_fit = xgb_base.fit(x_train, y_train)
```

```python
y_pred = xgb_base.predict(x_test)
y_test = le.fit_transform(y_test)
x_pred = le.inverse_transform(y_pred)
print(f"F1 Score: {f1_score(y_test,y_pred, pos_label= 1)}")
print(f"Accuracy Score: {accuracy_score(y_test,y_pred)}")
print(f"Recall Score: {recall_score(y_test,y_pred, pos_label=1)}")
print(f"Precision Score: {precision_score(y_test,y_pred, pos_label=1)}")

tabla=confusion_matrix(y_test, y_pred)
sns.heatmap(tabla,cmap='GnBu',annot=True,fmt='g')
plt.xlabel('Predicted')
plt.ylabel('True')
```

Hacemos una prediccion para kaggel

```python
test_copy = test.drop(['ID'], axis='columns', inplace=False)
y_pred = xgb_base.predict(test_copy)
prediccion = pd.DataFrame({'ID': test['ID'], 'sentimiento': y_pred.ravel()})
```

```python
def desencodear(pred):
  if pred == 1:
    return "positivo"
  else:
    return "negativo"
prediccion["sentimiento"] = prediccion["sentimiento"].apply(desencodear)
prediccion.to_csv('pred_xg_boost_tf.csv', index=False)
prediccion
     
```

## Le buscamos los hiperparametros al modelo base

```python
combinaciones = 10
k_folds = 10
metrica_fn = make_scorer(sk.metrics.f1_score)

estimadores = [ 100, 150, 160,200]
profundidad_max = [5,8,10,12]
learning_rate = [0.01 , 0.02 , 0.05, 0.1, 0.2, 0.3]
min_child_weight = [100,200,250,300]

params = {
        'max_depth': profundidad_max,
        'n_estimators': estimadores,
        'learning_rate': learning_rate,
        'min_child_weight' : min_child_weight
        }
xgb_entrenamiento = xgb.XGBClassifier()

parametros = RandomizedSearchCV(
                estimator=xgb_entrenamiento, 
                param_distributions = params, 
                cv=k_folds, 
                scoring=metrica_fn, 
                n_iter=combinaciones, 
                random_state=9)

parametros_fit = parametros.fit(x_train, y_train)
```

```python
xgb_optimizado = xgb.XGBClassifier(**parametros_fit.best_params_)
xgb_fit = xgb_optimizado.fit(x_train, y_train)
```

```python
y_pred = xgb_fit.predict(x_test)
y_test = le.fit_transform(y_test)
x_pred = le.inverse_transform(y_pred)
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
test
```

```python
test_copy = test
test_copy = test_copy.drop(['ID'], axis='columns', inplace=False)

y_pred = xgb_fit.predict(test_copy)
prediccion = pd.DataFrame({'ID': test['ID'], 'sentimiento': y_pred.ravel()})
print(prediccion.shape)

prediccion["sentimiento"] = prediccion["sentimiento"].apply(desencodear)
prediccion.to_csv('pred_xg_boost_tf.csv', index=False)
prediccion
prediccion.to_csv('pred_xgboost2_tf.csv', index=False)
```

```python
import joblib
filename = 'xgb_fit_tf.sav'
joblib.dump(xgb_fit, filename)
```
