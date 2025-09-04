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

# Red Neuronal con Bert


```python
#pip install transformers
#pip install torch
#pip install torch torchvision
```

```python
from transformers import AutoTokenizer, BertModel, BertTokenizer, AdamW, get_linear_schedule_with_warmup
import torch
import numpy as np
from sklearn.model_selection import train_test_split
from torch import nn, optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from textwrap import wrap
```

```python
# Inicialización
RANDOM_SEED = 42
MAX_LEN = 200 # Solo tomaremos las primeras 200 palabras de cada critica (hay restricciones de memoria en Colab)
BATCH_SIZE = 16
NCLASSES = 2

np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(device)
```

```python
df = pd.read_csv('train.csv')
df = df[0:10000] #recortamos el Dataset, solo usamos 10 mil
```

```python
print(df.head())
print(df.shape)
print("\n".join(wrap(df['review_es'][500])))
```

```python
# Reajustar dataset, sacamos label y agregamos "label" con valores 1 o 0
df['label'] = (df['sentimiento']=='positivo').astype(int)
df.drop('sentimiento', axis=1, inplace=True)
df.head()
```

```python
# TOKENIZACIÓN
PRE_TRAINED_MODEL_NAME = 'bert-base-cased'
tokenizer = BertTokenizer.from_pretrained(PRE_TRAINED_MODEL_NAME)
```

```python
# Ejemplo tokenización
sample_txt = 'I really loved that movie!'
tokens = tokenizer.tokenize(sample_txt)
token_ids = tokenizer.convert_tokens_to_ids(tokens)
print('Frase: ', sample_txt)
print('Tokens: ', tokens)
print('Tokens numéricos: ', token_ids)
```

```python
# Codificación para introducir a BERT
# max_length, cantidad de tokens, (si tenemos menos los deja vacíos)
# add_special_tokens agrega los tokens especiales: CLS, SEP y los vacíos, token PAD
# return_attention_mask: enmascara unicamente la primera parte, lo que está entre los tokens: CLS y SEP
encoding = tokenizer.encode_plus(
    sample_txt,
    max_length = 10,
    truncation = True,
    add_special_tokens = True,
    return_token_type_ids = False,
    return_attention_mask = True,
    return_tensors = 'pt'
)
```

```python
encoding.keys()
```

```python
print(tokenizer.convert_ids_to_tokens(encoding['input_ids'][0]))
print(encoding['input_ids'][0])
print(encoding['attention_mask'][0])
```

```python
# CREACIÓN DATASET
class IMDBDataset(Dataset):
  #max_len a leer
  def __init__(self,review_es,labels,tokenizer,max_len):
    self.review_es = review_es
    self.labels = labels
    self.tokenizer = tokenizer
    self.max_len = max_len

  def __len__(self):
      return len(self.review_es)

  def __getitem__(self, item):
    review_es = str(self.review_es[item])
    label = self.labels[item]
    encoding = tokenizer.encode_plus(
        review_es,
        max_length = self.max_len,
        truncation = True,
        add_special_tokens = True,
        return_token_type_ids = False,
        pad_to_max_length = True,
        return_attention_mask = True,
        return_tensors = 'pt'
        )

    return {
          'review_es': review_es,
          'input_ids': encoding['input_ids'].flatten(),
          'attention_mask': encoding['attention_mask'].flatten(),
          'label': torch.tensor(label, dtype=torch.long)
      }
```

```python
# Data loader:
def data_loader(df, tokenizer, max_len, batch_size):
  dataset = IMDBDataset(
      review_es = df.review_es.to_numpy(),
      labels = df.label.to_numpy(),
      tokenizer = tokenizer,
      max_len = MAX_LEN
  )

  return DataLoader(dataset, batch_size = BATCH_SIZE, num_workers = 4)
```

```python
df_train, df_test = train_test_split(df, test_size = 0.2, random_state=RANDOM_SEED)

train_data_loader = data_loader(df_train, tokenizer, MAX_LEN, BATCH_SIZE)
test_data_loader = data_loader(df_test, tokenizer, MAX_LEN, BATCH_SIZE)
```

```python
# EL MODELO!
class BERTSentimentClassifier(nn.Module):
    
  def __init__(self, n_classes):
    super(BERTSentimentClassifier, self).__init__()
    self.bert = BertModel.from_pretrained(PRE_TRAINED_MODEL_NAME,return_dict=False)
    self.drop = nn.Dropout(p=0.3) #evitamos el sobreentrenamiento (durante el entrenamiento, apagamos aleatoriamente el 30% de las neuronas)
    self.linear = nn.Linear(self.bert.config.hidden_size, n_classes) #768 neuronas de salidas de BERT, n_classes = 2 (positivo/negativo)

  #otro requerimiento de PyTorch: tengo que especificar el orden de las capas neuronales
  def forward(self, input_ids, attention_mask):
    _, cls_output = self.bert(
        input_ids = input_ids,
        attention_mask = attention_mask
    )
    drop_output = self.drop(cls_output)
    output = self.linear(drop_output)
    return output

```

```python
model = BERTSentimentClassifier(NCLASSES) #creamos el modelo
model = model.to(device) #device acá es la GPU, con esta linea le decimos que mande el modelo a la GPU
```

```python
print(model)
```

```python
# ENTRENAMIENTO
EPOCHS = 2
optimizer = AdamW(model.parameters(), lr=2e-5, correct_bias=False)
total_steps = len(train_data_loader) * EPOCHS  # 500 (500 lotes de 16 registros me da 8000)
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps = 0,
    num_training_steps = total_steps
)
loss_fn = nn.CrossEntropyLoss().to(device)
```

```python
# Iteración entrenamiento
def train_model(model, data_loader, loss_fn, optimizer, device, scheduler, n_examples):
  model = model.train() #requerimiento de pytorch, debe estar en modo train
  losses = []
  correct_predictions = 0
  for batch in data_loader:
    input_ids = batch['input_ids'].to(device)
    attention_mask = batch['attention_mask'].to(device)
    labels = batch['label'].to(device)
    outputs = model(input_ids = input_ids, attention_mask = attention_mask)
    _, preds = torch.max(outputs, dim=1) # cual es la maxima de las 2 salidas
    loss = loss_fn(outputs, labels) #calculamos la funcion de perdida de forma manual
    correct_predictions += torch.sum(preds == labels) #predicciones a corregir
    losses.append(loss.item())
    loss.backward() # aplicar backpropagation
    nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0) #normalizacion del gradiente, para mejorar el entrenamiento
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad() #reseteamos gradientes para la proxima iteracion
  return correct_predictions.double()/n_examples, np.mean(losses)

def eval_model(model, data_loader, loss_fn, device, n_examples):
  model = model.eval() #testeamos el modelo pasa a modo eval
  losses = []
  correct_predictions = 0
  with torch.no_grad(): #no modificar ningun parametro
    for batch in data_loader:
      input_ids = batch['input_ids'].to(device)
      attention_mask = batch['attention_mask'].to(device)
      labels = batch['label'].to(device)
      outputs = model(input_ids = input_ids, attention_mask = attention_mask)
      _, preds = torch.max(outputs, dim=1)
      loss = loss_fn(outputs, labels)
      correct_predictions += torch.sum(preds == labels)
      losses.append(loss.item())
  return correct_predictions.double()/n_examples, np.mean(losses)
```

```python
# Entrenamiento!!!

for epoch in range(EPOCHS):
  print('Epoch {} de {}'.format(epoch+1, EPOCHS))
  print('------------------')
  train_acc, train_loss = train_model(
      model, train_data_loader, loss_fn, optimizer, device, scheduler, len(df_train)
  )
  test_acc, test_loss = eval_model(
      model, test_data_loader, loss_fn, device, len(df_test)
  )
  print('Entrenamiento: Loss: {}, accuracy: {}'.format(train_loss, train_acc))
  print('Validación: Loss: {}, accuracy: {}'.format(test_loss, test_acc))
  print('')
```

```python

```
