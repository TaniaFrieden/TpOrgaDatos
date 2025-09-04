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

# Transformacion de datos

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
import nltk
from nltk.stem import SnowballStemmer
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.utils import shuffle

from nltk.tokenize import word_tokenize
from nltk.probability import FreqDist
from nltk.corpus import stopwords
import nltk
from langdetect import detect
```

```python
train=pd.read_csv('train.csv')
test = pd.read_csv('test.csv')
```

Borramos del dataset los datos faltantes

```python
train = train.drop(train[(train['review_es'].isna())].index)
```

Graficamos para ver si el dataset esta balanceado

```python
porcentaje = train['sentimiento'].value_counts(normalize=True)*100

porcentaje.plot(kind='bar',color=[(0,1,0),(1,0,0)])
plt.ylabel("Criticas")
plt.xlabel("Sentimiento")
plt.title("Sentimiento")
```

Buscamos todas las reviews que no estan en español y las borramos

```python
indices = []
for i, fila in train.iterrows():
    review = fila['review_es']
    if detect(review) != 'es':
        indices.append(i)
train.iloc[indices]
```

```python
train.drop(indices,inplace= True)
train.to_csv("train_sin_ingles.csv", index=False)

```

```python
train=pd.read_csv('train_sin_ingles.csv')
```

```python
import string
import re

train["review_es"] = train["review_es"].apply(str.lower)
# remuevo puntuacion
train["review_es"] = train["review_es"].apply(lambda x: re.sub('[%s]' % re.escape(string.punctuation), '' , x))
# remuevo espacios de mas
train["review_es"] = train["review_es"].apply(lambda x: re.sub(' +', ' ', x))
train

test["review_es"] = test["review_es"].apply(str.lower)
# remuevo puntuacion
test["review_es"] = test["review_es"].apply(lambda x: re.sub('[%s]' % re.escape(string.punctuation), '' , x))
# remuevo espacios de mas
test["review_es"] = test["review_es"].apply(lambda x: re.sub(' +', ' ', x))

```

```python
nltk.download('punkt')
nltk.download('stopwords')

dist = FreqDist()
sw_nltk = stopwords.words('spanish')
def numeracion_de_stopwords(texto):
  for word in word_tokenize(texto):
    if word in sw_nltk:
      dist[word.lower()] += 1
train["review_es"].apply(numeracion_de_stopwords)

```

```python
display(dist.most_common(50))
```

```python
stopw = []
for palabra in dist.most_common(50):
  stopw.append(palabra[0])
stopw.remove("no")
stopw.remove("más")
stopw.remove("mucho")
stopw.remove("poco")
stopw.remove("todos")
stopw.remove("todo")
stopw
```

```python
def remover_stopwords(texto):
  palabras = [palabra for palabra in texto.split() if palabra.lower() not in stopw]
  return " ".join(palabras)
train["review_es"] = train["review_es"].apply(remover_stopwords)
```

hacemos lo mismo para test

```python
test["review_es"] = test["review_es"].apply(remover_stopwords)
test
```

Simplificamos las palabras a sus formas raíz para reducir la dimensionalidad del texto y mejorar la eficacia de los modelos

```python
stemmer = SnowballStemmer('spanish')
def stem_sentence(sentence):
    words = nltk.word_tokenize(sentence)
    stemmed_words = [stemmer.stem(word) for word in words]
    return ' '.join(stemmed_words)

train['stemmed_review'] = train['review_es'].apply(stem_sentence)

test['stemmed_review'] = test['review_es'].apply(stem_sentence)
```

```python
train['stemmed_review'].head()
train.to_csv("train_sin_ingles_stemmeado.csv", index=False)
test.to_csv("test_stemmeado.csv", index=False)
```

```python
train=pd.read_csv('train_sin_ingles_stemmeado.csv')
test=pd.read_csv('test_stemmeado.csv')
```

## CountVectorizer


Vectorizamos las reviews.
CountVectorizer cuenta la frecuencia de ocurrencia de las palabras en un documento. Crea una matriz donde cada fila representa un documento y cada columna representa una palabra del vocabulario. Los valores en la matriz son las frecuencias de las palabras en cada documento.

```python
conectores = stopwords.words('spanish')
vectorizer = CountVectorizer(min_df=0.15, max_df=0.7,stop_words=conectores, token_pattern=r'\b(?:[^\d\W_])+\b')
X = vectorizer.fit_transform(train['stemmed_review'])
palabras = vectorizer.get_feature_names_out()
print(palabras)
print(len(palabras))
```

Ahora agregamos las palabras vectorizadas como columnas

```python
train['num_palabras'] = train['stemmed_review'].str.split().apply(len)
vectorizer = CountVectorizer(vocabulary=palabras)
matriz_caracteristicas_train = vectorizer.fit_transform(train['stemmed_review'])
for i, palabra in enumerate(palabras):
    train[palabra] = X.toarray()[:, i]
train.head(10)
```

Lo hacemos para test

```python
test['num_palabras'] = test['stemmed_review'].str.split().apply(len)

vectorizer = CountVectorizer(vocabulary=palabras)
matriz_caracteristicas_test = vectorizer.fit_transform(test['stemmed_review'])

for i, palabra in enumerate(palabras):
    test[palabra] = matriz_caracteristicas_test.toarray()[:, i]

```

```python
test.head(10)
```

<!-- #raw -->
Borramos las columnas ID y reviews_es y guardamos el dataset transformado
<!-- #endraw -->

```python
train.drop(columns=['review_es','stemmed_review'],inplace=True)
train.to_csv('train_vocabulario.csv', index=False)
```

```python
test.drop(columns=['review_es','stemmed_review'],inplace=True)

test.to_csv('test_vocabulario.csv', index=False)
```

```python
train
```

```python
test
```

## TfidfVectorizer


TfidfVectorizer calcula el peso de cada palabra en función de su frecuencia en el documento y su frecuencia en el corpus completo (conjunto de documentos). A diferencia de CountVectorizer, utiliza una ponderación que considera no solo la frecuencia de la palabra en un documento, sino también cuán común es esa palabra en el corpus. Esto ayuda a dar más importancia a las palabras que son más únicas en un documento y menos comunes en todo el corpus.

```python
train=pd.read_csv('train_sin_ingles_stemmeado.csv')
test=pd.read_csv('test_stemmeado.csv')
```

```python
# Obtener palabras conectores
conectores = stopwords.words('spanish')

# Configurar el vectorizador con parámetros personalizados
vectorizertf = TfidfVectorizer(min_df=0.1, max_df=0.8, stop_words=conectores, ngram_range=(1, 3),token_pattern=r'\b(?:[^\d\W_])+\b', max_features = 81)
X = vectorizertf.fit_transform(train['stemmed_review'])

# Obtener las palabras extraídas por el vectorizador
palabrasTf = vectorizertf.get_feature_names_out()
X = pd.DataFrame(X.toarray(), columns=palabrasTf)
print(palabrasTf)
print(len(palabrasTf))
```

```python
vectorizertflargo = TfidfVectorizer(min_df=0.001, max_df=1.0, stop_words=conectores, ngram_range=(2, 3),token_pattern=r'\b(?:[^\d\W_])+\b', max_features = 500)
Xlargo = vectorizertflargo.fit_transform(train['stemmed_review'])

```

```python
palabrasTf = vectorizertflargo.get_feature_names_out()
Xlargodf = pd.DataFrame(Xlargo.toarray(), columns=palabrasTf)
Xlargodf.head(3)

```

```python
suma_tfidf_por_palabra = Xlargodf.sum(axis=0)

# Ordenar las palabras por la suma de TF-IDF en orden descendente
palabras_ordenadas = suma_tfidf_por_palabra.sort_values(ascending=False)
df_reordenado = Xlargodf[palabras_ordenadas.index]

# Imprimir las palabras ordenadas
print(palabras_ordenadas)
df_reordenado.head(3)
```

```python
Xlargodf.columns
#Xlargodf2 = Xlargodf['val pen','much mas']

Xlargodf = Xlargodf[['val pen', 'much mas', 'mejor pelicul', 'tan mal', 'buen pelicul', 'pelicul mas', 'peor pelicul', 'much mejor',
                      'podr hab sid', 'gust pelicul', 'mas alla', 'gran pelicul', 'band sonor', 'aun asi', 'aun mas', 'baj presupuest',
                      'bastant bien', 'bastant buen', 'mal pelicul', 'bien hech', 'pelicul mal', 'obra maestr', 'bien hech', 'disfrut pelicul']]

X = pd.concat([X, Xlargodf], axis=1)
display(X)
```

```python

# Tambien lo hacemos para test
X =  vectorizertf.transform(test['stemmed_review'])
Xlargodf =   vectorizertflargo.transform(test['stemmed_review'])

suma_tfidf_por_palabra = Xlargodf.sum(axis=0)
palabras_ordenadas = suma_tfidf_por_palabra.sort_values(ascending=False)
df_reordenado = Xlargodf[palabras_ordenadas.index]
display(Xlargodf)
Xlargodf = Xlargodf[['val pen', 'much mas', 'mejor pelicul', 'tan mal', 'buen pelicul', 'pelicul mas', 'peor pelicul', 'much mejor',
                      'podr hab sid', 'gust pelicul', 'mas alla', 'gran pelicul', 'band sonor', 'aun asi', 'aun mas', 'baj presupuest',
                      'bastant bien', 'bastant buen', 'mal pelicul', 'bien hech', 'pelicul mal', 'obra maestr', 'bien hech', 'disfrut pelicul']]


# Obtener las palabras extraídas por el vectorizador
palabrasTf = vectorizertf.get_feature_names_out()
palabrasTflargo = vectorizertflargo.get_feature_names_out()

```

```python
# Obtener las características TF-IDF como un DataFrame
df_tf_idf = pd.DataFrame(X.toarray(), columns=palabrasTf)

# Concatenar el DataFrame original con el nuevo DataFrame de características
test = pd.concat([test, df_tf_idf], axis=1)

# Ver las primeras filas del DataFrame con las nuevas características
test.head(5)
```

```python
train.drop(columns=['review_es','stemmed_review'],inplace=True)
train.to_csv('train_vocabulario_tf.csv', index=False)
```

```python
test.drop(columns=['review_es','stemmed_review'],inplace=True)

test.to_csv('test_vocabulario_tf.csv', index=False)
```
