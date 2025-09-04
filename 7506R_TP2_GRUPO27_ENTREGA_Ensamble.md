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

# Ensamble Stacking (Xgboost, random forest y Bayes Naive)

```python
import warnings
import os
from IPython.display import display_html,display,HTML
warnings.filterwarnings('always')
warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.simplefilter(action='ignore', category=UserWarning)
import numpy as np
import pandas as pd
import sklearn as sk
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.ensemble import VotingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegressionCV
import xgboost as xgb
from sklearn.metrics import make_scorer, precision_recall_curve, roc_curve, recall_score, accuracy_score,f1_score,precision_score
from sklearn import preprocessing

from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.model_selection import StratifiedKFold, cross_validate
import joblib
```

```python
 xg_boost = joblib.load('xgb_fit_tf.sav')
 random_forest= joblib.load('Random_forest_optimizado.sav')
bayes_naive = joblib.load('bayes_naive_ensamble.sav')
```

```python
train = pd.read_csv('train_vocabulario.csv',encoding='utf-8')
test = pd.read_csv('test_vocabulario.csv',encoding='utf-8')

ds_x=train.drop(['sentimiento'], axis='columns', inplace=False)
ds_y = train['sentimiento'].copy()

x_train, x_test, y_train, y_test = train_test_split(ds_x, 
                                                    ds_y,
                                                    test_size=0.15,  #proporcion 70/30
                                                    random_state=4, #semilla
                                                    stratify=train["sentimiento"].values)

```

```python
 modelo_stacking = StackingClassifier(estimators=[('random_forest', random_forest),('bayes', bayes_naive), ('XGB',xg_boost)], 
                                    final_estimator=LogisticRegressionCV(),
                                    passthrough=True, 
                                    cv=5,
                                    verbose=2)
modelo_stacking.fit(x_train,y_train)
```

```python
y_pred = modelo_stacking.predict(x_test)
print(f"F1 Score: {f1_score(y_test,y_pred, pos_label='positivo')}")
print(f"Accuracy Score: {accuracy_score(y_test,y_pred)}")
print(f"Recall Score: {recall_score(y_test,y_pred,pos_label='positivo')}")
print(f"Precision Score: {precision_score(y_test,y_pred,pos_label='positivo')}")

tabla=confusion_matrix(y_test, y_pred)
sns.heatmap(tabla,cmap='GnBu',annot=True,fmt='g')
plt.xlabel('Predicted')
plt.ylabel('True')
```

```python
y_pred_kaggle = modelo_stacking.predict(test)
y_pred_kaggle

```

```python
df_kaggle_red = pd.DataFrame({'ID': test['ID'], 'sentimiento': y_pred_kaggle})
df_kaggle_red.to_csv('pred_stacking.csv', index=False)
df_kaggle_red.head(10)
```

```python
import joblib
filename = 'ensamble_tf.sav'
joblib.dump(modelo_stacking, filename)
```
