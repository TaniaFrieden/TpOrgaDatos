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
#pip install nltk
```

# Bayes naive

```python
import pandas as pd
import numpy as np
import seaborn as sbn
import matplotlib.pyplot as plt
from IPython.display import display_html,display,HTML
import warnings
pd.set_option('display.max_columns', None)
warnings.filterwarnings("ignore", "is_categorical_dtype")
warnings.filterwarnings('always')
warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.simplefilter(action='ignore', category=UserWarning)

from sklearn.model_selection import train_test_split

import os
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import StratifiedKFold, cross_validate
import joblib
from sklearn.metrics import make_scorer, precision_recall_curve, roc_curve, recall_score, accuracy_score,f1_score

import nltk
from nltk.stem import SnowballStemmer
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.utils import shuffle

from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV

from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score

import seaborn as sns
from sklearn.datasets import fetch_20newsgroups


from sklearn.metrics import confusion_matrix, classification_report
from sklearn.metrics import accuracy_score, recall_score, precision_score, confusion_matrix
from sklearn.metrics import make_scorer, f1_score

from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import uniform
```

```python
train=pd.read_csv('train_sin_ingles_stemmeado.csv')
test = pd.read_csv('test_stemmeado.csv')


```

```python
df_x=train.drop(['sentimiento','ID'], axis='columns', inplace=False)
df_y = train['sentimiento'].copy()
```

```python
X_train, x_test, y_train, y_test = train_test_split(df_x.stemmed_review, 
                                                    df_y,
                                                    test_size=0.3,
                                                    random_state=25,
                                                    shuffle=True)
```

```python
X_train
```

```python
y_train
```

```python
model = make_pipeline(TfidfVectorizer(), MultinomialNB())
model2 = make_pipeline(CountVectorizer(), MultinomialNB())
model.fit(X_train, y_train)
model2.fit(X_train, y_train)
predicted_categories = model.predict(x_test)
predicted_categories_2 = model2.predict(x_test)
```

```python
sns.set()  # use seaborn plotting style

mat = confusion_matrix(y_test, predicted_categories)
class_names = ["Positivo", "Negativo"]  # Reemplaza esto con tus nombres de clase reales
sns.heatmap(mat.T, square=True, annot=True, fmt="d", xticklabels=class_names, yticklabels=class_names)
plt.xlabel("Predicted label")
plt.ylabel("True label")
plt.show()

print("Accuracy con TfidfVectorizer: {}".format(accuracy_score(y_test, predicted_categories)))
print("Precision usando TfidfVectorizer: {}".format(precision_score(y_test, predicted_categories, average='micro')))
print("Accuracy count is: {}".format(accuracy_score(y_test, predicted_categories_2)))
print("Precision count is: {}".format(precision_score(y_test, predicted_categories_2, average='micro')))

```

## Metricas con TfidfVectorizer

```python
print(f"F1 Score: {f1_score(y_test,predicted_categories, pos_label= 'positivo')}")
print(f"Accuracy Score: {accuracy_score(y_test,predicted_categories)}")
print(f"Recall Score: {recall_score(y_test,predicted_categories, pos_label='positivo')}")
print(f"Precision Score: {precision_score(y_test,predicted_categories, pos_label='positivo')}")

cm = confusion_matrix(y_test,predicted_categories)
sns.heatmap(cm, cmap='Blues',annot=True,fmt='g')
plt.xlabel('Predicted')
plt.ylabel('True')
```

## Metricas con Count

```python
print(f"F1 Score: {f1_score(y_test,predicted_categories_2, pos_label= 'positivo')}")
print(f"Accuracy Score: {accuracy_score(y_test,predicted_categories_2)}")
print(f"Recall Score: {recall_score(y_test,predicted_categories_2, pos_label='positivo')}")
print(f"Precision Score: {precision_score(y_test,predicted_categories_2, pos_label='positivo')}")

cm = confusion_matrix(y_test,predicted_categories_2)
sns.heatmap(cm, cmap='Blues',annot=True,fmt='g')
plt.xlabel('Predicted')
plt.ylabel('True')

#Reporte
print(classification_report(y_test,predicted_categories_2))
```

```python
test.head()
```

```python
y_pred = model.predict(test.stemmed_review)
prediccion = pd.DataFrame({'ID': test['ID'], 'sentimiento': y_pred.ravel()})
print(prediccion.shape)
prediccion.to_csv('pred_Bayes_Naive.csv', index=False)
```

```python
prediccion.head()
```

```python
import joblib
filename = 'BayesNaive_v4.sav'
joblib.dump(model, filename)
```

```python

pipeline = Pipeline([
    ('tfidfvectorizer', TfidfVectorizer()),
    ('multinomialnb', MultinomialNB())
])

param_dist = {
    'tfidfvectorizer__max_features': [1000, 2000, 3000, 5000],
    'tfidfvectorizer__ngram_range': [(1, 1), (1, 2), (1, 3)],
    'tfidfvectorizer__min_df': [1, 2, 3],
    'tfidfvectorizer__max_df': [0.8, 0.9, 1.0],
    'tfidfvectorizer__stop_words': [None, 'spanish'],
    'multinomialnb__alpha': uniform(0.1, 2.0)  # Distribución uniforme para el parámetro alpha
}

random_search = RandomizedSearchCV(pipeline, param_distributions=param_dist, n_iter=20, cv=5, random_state=42)
random_search.fit(X_train, y_train)

best_params = random_search.best_params_
best_score = random_search.best_score_

print("Mejores parámetros:", best_params)
print("Mejor puntuación:", best_score)
```

```python
best_params = {'multinomialnb__alpha': 0.4976848081776103,
               'tfidfvectorizer__max_df': 1.0,
               'tfidfvectorizer__max_features': 3000,
               'tfidfvectorizer__min_df': 1,
               'tfidfvectorizer__ngram_range': (1, 3),
               'tfidfvectorizer__stop_words': None}

model3 = Pipeline([
    ('tfidfvectorizer', TfidfVectorizer(max_features=best_params['tfidfvectorizer__max_features'],
                                        ngram_range=best_params['tfidfvectorizer__ngram_range'],
                                        min_df=best_params['tfidfvectorizer__min_df'],
                                        max_df=best_params['tfidfvectorizer__max_df'],
                                        stop_words=best_params['tfidfvectorizer__stop_words'])),
    ('multinomialnb', MultinomialNB(alpha=best_params['multinomialnb__alpha']))
])
model3.fit(X_train, y_train)

```

```python
predicted_categories = model3.predict(x_test)
print(f"F1 Score: {f1_score(y_test,predicted_categories, pos_label= 'positivo')}")
print(f"Accuracy Score: {accuracy_score(y_test,predicted_categories)}")
print(f"Recall Score: {recall_score(y_test,predicted_categories, pos_label='positivo')}")
print(f"Precision Score: {precision_score(y_test,predicted_categories, pos_label='positivo')}")

cm = confusion_matrix(y_test,predicted_categories)
sns.heatmap(cm, cmap='Blues',annot=True,fmt='g')
plt.xlabel('Predicted')
plt.ylabel('True')
```

```python
test_copy = test.drop(['ID', 'review_es'], axis='columns', inplace=False)
display(test_copy)
```

```python
y_pred = model3.predict(test.stemmed_review)
prediccion = pd.DataFrame({'ID': test['ID'], 'sentimiento': y_pred.ravel()})
print(prediccion.shape)
prediccion.to_csv('pred_Bayes_Naive8.csv', index=False)
prediccion.head()
```

```python
import joblib
filename = 'bayes_naive_opt.sav'
joblib.dump(model3, filename)
```

## Bayes para ensamble


Ahora crearemos un modelo con el alpha encontrado previamente pero utilizando el dataframe modificado previamente en la nootebook de 'transformacion de datos', de esta manera podremos usar este modelo en un modelo de ensamble mas adelante

```python
train = pd.read_csv('train_vocabulario_tf.csv',encoding='utf-8')
test = pd.read_csv('test_vocabulario_tf.csv',encoding='utf-8')
```

```python
df_x=train.drop(['sentimiento','ID'], axis='columns', inplace=False)
df_y = train['sentimiento'].copy()
```

```python
X_train, x_test, y_train, y_test = train_test_split(df_x, 
                                                    df_y,
                                                    test_size=0.3,
                                                    random_state=25,
                                                    shuffle=True)
```

```python
model4 = MultinomialNB(alpha=0.4976848081776103)
model4.fit(X_train, y_train)
```

```python
predicted_categories = model4.predict(x_test)

print(f"F1 Score: {f1_score(y_test,predicted_categories, pos_label= 'positivo')}")
print(f"Accuracy Score: {accuracy_score(y_test,predicted_categories)}")
print(f"Recall Score: {recall_score(y_test,predicted_categories, pos_label='positivo')}")
print(f"Precision Score: {precision_score(y_test,predicted_categories, pos_label='positivo')}")

cm = confusion_matrix(y_test,predicted_categories)
sns.heatmap(cm, cmap='Blues',annot=True,fmt='g')
plt.xlabel('Predicted')
plt.ylabel('True')
```

```python
test_copy = test.drop(['ID'], axis='columns', inplace=False)
y_pred = model4.predict(test_copy)
prediccion = pd.DataFrame({'ID': test['ID'], 'sentimiento': y_pred.ravel()})
print(prediccion.shape)
prediccion.to_csv('pred_Bayes_Naive4.csv', index=False)
prediccion.head()
```

```python
import joblib
filename = 'bayes_naive_ensamble.sav'
joblib.dump(model4, filename)
```
