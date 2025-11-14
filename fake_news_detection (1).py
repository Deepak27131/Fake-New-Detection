import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Step 1: Dataset load
true_df = pd.read_csv('/mnt/data/True.csv')
fake_df = pd.read_csv('/mnt/data/Fake.csv')

print("True shape:", true_df.shape)
print("Fake shape:", fake_df.shape)

# Step 2: Label add
true_df['label'] = 1
fake_df['label'] = 0

# Step 3: Combine
data = pd.concat([true_df, fake_df], axis=0)
print("Combined shape:", data.shape)

# Step 4: Shuffle
from sklearn.utils import shuffle
data = shuffle(data).reset_index(drop=True)

# Step 5: Check null
print(data.isnull().sum())

# Step 6: Text + label
x = data['text']
y = data['label']

# Step 7: Preprocess (simple lower)
x = x.apply(lambda x: x.lower())

# Step 8: Split
data_len = x.apply(lambda x: len(x.split()))
plt.hist(data_len, bins=100)
plt.xlabel("No of words")
plt.ylabel("Frequency")
plt.title("Text Length Distribution")
plt.show()

from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# Step 9: Tokenizer
from keras.preprocessing.text import Tokenizer
from keras.utils import pad_sequences

max_words = 5000
max_len = 500

tokenizer = Tokenizer(num_words=max_words)
tokenizer.fit_on_texts(x_train)

x_train_seq = tokenizer.texts_to_sequences(x_train)
x_test_seq = tokenizer.texts_to_sequences(x_test)

x_train_pad = pad_sequences(x_train_seq, maxlen=max_len)
x_test_pad = pad_sequences(x_test_seq, maxlen=max_len)

# Step 10: Build model
from keras.models import Sequential
from keras.layers import Embedding, LSTM, Dense, Dropout

model = Sequential()
model.add(Embedding(max_words, 100, input_length=max_len))
model.add(LSTM(128, dropout=0.2, recurrent_dropout=0.2))
model.add(Dense(1, activation='sigmoid'))

model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
model.summary()

# Step 11: Train
history = model.fit(x_train_pad, y_train, validation_data=(x_test_pad, y_test), epochs=5, batch_size=64)

# Step 12: Accuracy graph
plt.plot(history.history['accuracy'], label='Train Acc')
plt.plot(history.history['val_accuracy'], label='Val Acc')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.title('Accuracy Graph')
plt.show()

# Step 13: Loss graph
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.title('Loss Graph')
plt.show()

# Step 14: Evaluate
score = model.evaluate(x_test_pad, y_test, verbose=0)
print("Test Accuracy:", score[1])

# Done! 🎉
