
import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn import preprocessing
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, GlobalAveragePooling1D, Dense

# 1. Load Data
data = pd.read_csv("news.csv")
data = data.drop(["Unnamed: 0"], axis=1)

# 2. Encode Labels
le = preprocessing.LabelEncoder()
data['label'] = le.fit_transform(data['label'])

# 3. Split Data
X = data['text']
y = data['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)

# 4. Tokenize
tokenizer = Tokenizer(oov_token="<OOV>")
tokenizer.fit_on_texts(X_train)

vocab_size = len(tokenizer.word_index) + 1
max_length = 200

train_seq = tokenizer.texts_to_sequences(X_train)
test_seq = tokenizer.texts_to_sequences(X_test)

train_pad = pad_sequences(train_seq, maxlen=max_length, padding='post')
test_pad = pad_sequences(test_seq, maxlen=max_length, padding='post')

# 5. Build Model
model = Sequential([
    Embedding(vocab_size, 64, input_length=max_length),
    GlobalAveragePooling1D(),
    Dense(24, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

# 6. Train
print("\n🔁 Training model...\n")
model.fit(train_pad, y_train, epochs=5, validation_data=(test_pad, y_test), verbose=2)

# 7. Evaluate
loss, acc = model.evaluate(test_pad, y_test, verbose=0)
print(f"\n✅ Model Accuracy: {acc * 100:.2f}%")

# 8. Test Prediction
sample_text = ["Government launches new AI scheme for students in India"]
sample_seq = tokenizer.texts_to_sequences(sample_text)
sample_pad = pad_sequences(sample_seq, maxlen=max_length, padding='post')

prediction = model.predict(sample_pad)[0][0]

print("\n📰 News:", sample_text[0])
print("🔍 Prediction Score:", prediction)

if prediction > 0.5:
    print("📢 Result: REAL News")
else:
    print("🚨 Result: FAKE News")





# import os
# os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

# import numpy as np
# import pandas as pd
# import tensorflow as tf
# from sklearn.model_selection import train_test_split
# from sklearn import preprocessing
# from tensorflow.keras.preprocessing.text import Tokenizer
# from tensorflow.keras.preprocessing.sequence import pad_sequences

# data = pd.read_csv("news.csv")
# data.head()

# data = data.drop(["Unnamed: 0"], axis=1)
# data.head(5)

# le = preprocessing.LabelEncoder()
# le.fit(data['label'])
# data['label'] = le.transform(data['label'])

# embedding_dim = 50
# max_length = 54
# padding_type = 'post'
# trunc_type = 'post'
# oov_tok = "<OOV>"
# training_size = 3000
# test_portion = 0.1

# title = []
# text = []
# labels = []
# for x in range(training_size):
#     title.append(data['title'][x])
#     text.append(data['text'][x])
#     labels.append(data['label'][x])

# tokenizer1 = Tokenizer()
# tokenizer1.fit_on_texts(title)
# word_index1 = tokenizer1.word_index
# vocab_size1 = len(word_index1)
# sequences1 = tokenizer1.texts_to_sequences(title)
# padded1 = pad_sequences(sequences1, padding=padding_type, truncating=trunc_type)

# split = int(test_portion * training_size)
# training_sequences1 = padded1[split:training_size]
# test_sequences1 = padded1[0:split]
# test_labels = labels[0:split]
# training_labels = labels[split:training_size]

# training_sequences1 = np.array(training_sequences1)
# test_sequences1 = np.array(test_sequences1)

# print("Fake News Detection Project is running successfully!")



