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

# RNN

```python
import tensorflow as tf
from tensorflow import keras
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
```

```python
# print videocard
print("Num GPUs Available: ", len(tf.config.experimental.list_physical_devices('GPU')))
tf.config.get_visible_devices()
```

```python
try:
    # Disable all GPUS
    tf.config.set_visible_devices([], 'GPU')
    visible_devices = tf.config.get_visible_devices()
    for device in visible_devices:
        assert device.device_type != 'GPU'
except:
    # Invalid device or cannot modify virtual devices once initialized.
    pass
```

```python
df = pd.read_csv('train_sin_ingles.csv')
#df = df[0:10000]

```

```python
with open('train_sin_ingles.csv', 'r', encoding='utf-8') as f:
  train_text = f.read()
```

```python
tokenizer = keras.preprocessing.text.Tokenizer(char_level=True)
tokenizer.fit_on_texts([train_text])
```

```python
[encoded] = np.array(tokenizer.texts_to_sequences([train_text])) - 1
```

```python
encoded[0:100]
```

```python
dataset_size = len(encoded)
```

```python
#Split into training, validation and test
train_size = dataset_size * 90 // 100
dataset = tf.data.Dataset.from_tensor_slices(encoded[:train_size])
print("training is")
print(train_size)
```

```python
n_steps = 100
window_length = n_steps + 1 # target = input shifted 1 character ahead
dataset = dataset.window(window_length, shift=1, drop_remainder=True)
```

```python
dataset
```

```python
dataset = dataset.flat_map(lambda window: window.batch(window_length))
```

```python
dataset
```

```python
dataset = dataset.map(lambda X_batch, Y_batch: (tf.one_hot(X_batch, depth=max_id), Y_batch))

```
