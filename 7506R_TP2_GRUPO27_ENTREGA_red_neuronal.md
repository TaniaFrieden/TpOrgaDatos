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
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import LabelEncoder
import numpy as np
import pandas as pd

from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras import regularizers

from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, recall_score, precision_score, confusion_matrix, make_scorer, f1_score

from sklearn.model_selection import train_test_split
import seaborn as sns
import sklearn as sk

import matplotlib.pyplot as plt
from keras.layers import Dense, Embedding, Flatten

from keras.preprocessing.text import Tokenizer
from keras.utils import pad_sequences
from keras.models import Sequential
from keras.layers import Embedding, LSTM, Dense, GRU, Dropout




```

# Red Neuronal

```python
train = pd.read_csv('train_vocabulario_tf.csv',encoding='utf-8')
test = pd.read_csv('test_vocabulario_tf.csv',encoding='utf-8')

ds_x=train.drop(['sentimiento','ID'], axis='columns', inplace=False)
train['sentimiento'] = (train['sentimiento'] =='positivo').astype(int)
ds_y = train['sentimiento'].copy()

x_train, x_test, y_train, y_test = train_test_split(ds_x, 
                                                    ds_y,
                                                    test_size=0.15,  #proporcion 70/30
                                                    random_state=4, #semilla
                                                    stratify=train["sentimiento"].values)

```

```python
y_train
```

```python

#Inicializamos los pesos para las capas
kernel_initializer = tf.keras.initializers.GlorotUniform(seed=42)
bias_initializer = tf.keras.initializers.Zeros()
tf.random.set_seed(42)

label_encoder = LabelEncoder()
y_train_encoded = label_encoder.fit_transform(y_train)

red_neuronal = keras.Sequential([
    keras.layers.Dense(64, activation='relu', input_shape=(len(x_train.columns),),
                       kernel_initializer=kernel_initializer, bias_initializer=bias_initializer),

    keras.layers.Dense(32, activation='relu',
                       kernel_initializer=kernel_initializer, bias_initializer=bias_initializer),

    keras.layers.Dense(1, activation='sigmoid',
                       kernel_initializer=kernel_initializer, bias_initializer=bias_initializer)
])

red_neuronal.compile(
  optimizer= 'adam',
  loss='binary_crossentropy',
  metrics=['accuracy','Precision','Recall'])

history = red_neuronal.fit(x_train,y_train_encoded,epochs=10,
                           batch_size=32,
                           verbose=False)
```

```python

y_test_onehot = label_encoder.fit_transform(y_test)
loss, accuracy, precision, recall = red_neuronal.evaluate(x_test,y_test_onehot)
print(f"Perdida: {loss}")
print(f"Acurracy: {accuracy}")
print(f"Precision: {precision}")
print(f"Recall: {recall}")

y_pred = red_neuronal.predict(x_test)
y_pred = np.round(y_pred).astype(int)
print(f"f1_score: {f1_score(y_test_onehot,y_pred)}")

tabla = confusion_matrix(y_test_onehot,y_pred)
sns.heatmap(tabla,cmap='GnBu',annot=True,fmt='g')
plt.xlabel('Predicted')
plt.ylabel('True')
```

```python
accuracy = history.history['accuracy']
recall = history.history['recall']
presicion = history.history['precision']
loss = history.history['loss']
epochs = range(1, len(accuracy) + 1)


plt.plot(epochs, accuracy, 'b', label='Entrenamiento del Accuracy')
plt.title('Entrenamiento y Validacion del Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.show()

plt.plot(epochs, recall, 'b', label='Entrenamiento del Recall')
plt.title('Entrenamiento y Validacion del Recall')
plt.xlabel('Epochs')
plt.ylabel('Recall')
plt.show()

plt.plot(epochs, presicion, 'b', label='Entrenamiento de la Precision')
plt.title('Entrenamiento y Validacion de la Precision')
plt.xlabel('Epochs')
plt.ylabel('Presicion')
plt.show()

plt.plot(epochs, loss, 'b', label='Entrenamiento de la Perdida')
plt.title('Entrenamiento y Validacion de la Perdida')
plt.xlabel('Epochs')
plt.ylabel('Presicion')
plt.show()
```

```python
test_copy = test.copy()
test_copy = test.drop(['ID'], axis='columns', inplace=False)
predictions = red_neuronal.predict(test_copy)

y_pred = red_neuronal.predict(test_copy)
y_pred = np.round(y_pred).astype(int)

predicted_sentiments = ['positivo' if pred > 0.5 else 'negativo' for pred in predictions]

```

```python
df_kaggle_red = pd.DataFrame({'ID': test['ID'], 'sentimiento': predicted_sentiments})
df_kaggle_red.to_csv('pred_red_tf.csv', index=False)
df_kaggle_red.head(10)
```

# Busqueda de mejores hiperparametros y arquitectura

```python
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras import regularizers

red_neuronal = keras.Sequential([
    keras.layers.Dense(90, activation='relu', input_shape=(len(x_train.columns),),
                       kernel_initializer=kernel_initializer, bias_initializer=bias_initializer),

    keras.layers.Dense(87, activation='relu',
                       kernel_initializer=kernel_initializer, bias_initializer=bias_initializer),

    keras.layers.Dropout(0.16),
#n=125 , l2=0,032
    keras.layers.Dense(125, activation='relu',kernel_regularizer=regularizers.L1L2(l2=0.032),
                       kernel_initializer=kernel_initializer, bias_initializer=bias_initializer),
    keras.layers.Dropout(0.15),

    keras.layers.Dense(135, activation='relu',kernel_regularizer=regularizers.L1L2(l2=0.021),
                       kernel_initializer=kernel_initializer, bias_initializer=bias_initializer),
    keras.layers.Dropout(0.16),

    keras.layers.Dense(1, activation='sigmoid',
                       kernel_initializer=kernel_initializer, bias_initializer=bias_initializer)
])
#early_stopping = EarlyStopping(monitor='recall',patience=10)
red_neuronal.compile(
  optimizer= Adam(learning_rate=0.004),
  loss='binary_crossentropy',
  metrics=['accuracy','Precision','Recall'])

history = red_neuronal.fit(x_train,y_train_encoded,epochs=42,
                           batch_size=89,
                          # callbacks=[early_stopping],
                           verbose=False)
     

y_test_onehot = label_encoder.fit_transform(y_test)
loss, accuracy, precision, recall = red_neuronal.evaluate(x_test,y_test_onehot)
print(f"Perdida: {loss}")
print(f"Acurracy: {accuracy}")
print(f"Precision: {precision}")
print(f"Recall: {recall}")

y_pred = red_neuronal.predict(x_test)
y_pred = np.round(y_pred).astype(int)
print(f"f1_score: {f1_score(y_test_onehot,y_pred)}")

tabla = confusion_matrix(y_test_onehot,y_pred)
sns.heatmap(tabla,cmap='GnBu',annot=True,fmt='g')
plt.xlabel('Predicted')
plt.ylabel('True')
```

```python
accuracy = history.history['accuracy']
recall = history.history['recall']
presicion = history.history['precision']
loss = history.history['loss']
epochs = range(1, len(accuracy) + 1)


plt.plot(epochs, accuracy, 'b', label='Entrenamiento del Accuracy')
plt.title('Entrenamiento y Validacion del Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.show()

plt.plot(epochs, recall, 'b', label='Entrenamiento del Recall')
plt.title('Entrenamiento y Validacion del Recall')
plt.xlabel('Epochs')
plt.ylabel('Recall')
plt.show()

plt.plot(epochs, accuracy, 'b', label='Entrenamiento de la Precision')
plt.title('Entrenamiento y Validacion de la Precision')
plt.xlabel('Epochs')
plt.ylabel('Presicion')
plt.show()


plt.plot(epochs, loss, 'b', label='Entrenamiento de la Perdida')
plt.title('Entrenamiento y Validacion de la Perdida')
plt.xlabel('Epochs')
plt.ylabel('Presicion')
plt.show()
```

```python
from tensorflow.keras.optimizers import Adam

red_neuronal = keras.Sequential([
    keras.layers.Dense(90, activation='relu', input_shape=(len(x_train.columns),),
                       kernel_initializer=kernel_initializer, bias_initializer=bias_initializer),

    keras.layers.Dense(87, activation='relu',
                       kernel_initializer=kernel_initializer, bias_initializer=bias_initializer),
    
    keras.layers.Dropout(0.20),

    keras.layers.Dense(75, activation='relu',
                       kernel_initializer=kernel_initializer, bias_initializer=bias_initializer),
    keras.layers.Dropout(0.15),

    keras.layers.Dense(1, activation='sigmoid',
                       kernel_initializer=kernel_initializer, bias_initializer=bias_initializer)
])

red_neuronal.compile(
  optimizer= Adam(learning_rate=0.003),
  loss='binary_crossentropy',
  metrics=['accuracy','Precision','Recall'])

history = red_neuronal.fit(x_train,y_train_encoded,epochs=12,
                           batch_size=36,
                           verbose=False)
```

```python
y_test_onehot = label_encoder.fit_transform(y_test)
loss, accuracy, precision, recall = red_neuronal.evaluate(x_test,y_test_onehot)
print(f"Perdida: {loss}")
print(f"Acurracy: {accuracy}")
print(f"Precision: {precision}")
print(f"Recall: {recall}")

y_pred = red_neuronal.predict(x_test)
y_pred = np.round(y_pred).astype(int)
print(f"f1_score: {f1_score(y_test_onehot,y_pred)}")

tabla = confusion_matrix(y_test_onehot,y_pred)
sns.heatmap(tabla,cmap='GnBu',annot=True,fmt='g')
plt.xlabel('Predicted')
plt.ylabel('True')
```

```python
accuracy = history.history['accuracy']
recall = history.history['recall']
presicion = history.history['precision']
loss = history.history['loss']
epochs = range(1, len(accuracy) + 1)


plt.plot(epochs, accuracy, 'b', label='Entrenamiento del Accuracy')
plt.title('Entrenamiento y Validacion del Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.show()

plt.plot(epochs, recall, 'b', label='Entrenamiento del Recall')
plt.title('Entrenamiento y Validacion del Recall')
plt.xlabel('Epochs')
plt.ylabel('Recall')
plt.show()

plt.plot(epochs, accuracy, 'b', label='Entrenamiento de la Precision')
plt.title('Entrenamiento y Validacion de la Precision')
plt.xlabel('Epochs')
plt.ylabel('Presicion')
plt.show()


plt.plot(epochs, loss, 'b', label='Entrenamiento de la Perdida')
plt.title('Entrenamiento y Validacion de la Perdida')
plt.xlabel('Epochs')
plt.ylabel('Presicion')
plt.show()
```

```python
y_pred_kaggle = red_neuronal.predict(test_copy)
predicted_sentimentss = ['positivo' if pred > 0.5 else 'negativo' for pred in predictions]

```

```python
df_kaggle_red = pd.DataFrame({'ID': test['ID'], 'sentimiento': predicted_sentimentss})
df_kaggle_red.to_csv('pred_redopt_tf.csv', index=False)
df_kaggle_red.head(10)
```

```python
import joblib
filename = 'red_tf.sav'
joblib.dump(red_neuronal, filename)
```
