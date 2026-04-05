

# import os
# os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"


# import numpy as np
# import pandas as pd
# import tensorflow as tf
# from sklearn.model_selection import train_test_split
# from sklearn.feature_extraction.text import TfidfVectorizer
# from sklearn.linear_model import LogisticRegression
# from sklearn.metrics import accuracy_score

# # Sample dataset

# data = {
#     'news': [
#         "Breaking news: Scientists discovered water on Mars!",
#         "Aliens landed in my backyard last night",
#         "Government announces new policy for education.",
#         "Click here to win a free iPhone",
#         "Elections will be held next month across the country.",
#         "Man claims he can fly using homemade wings",
#         "New technology reduces electricity bills by 50%.",
#         "Win $10000 now by clicking this link",
#     ],
#     'label': [1, 0, 1, 0, 1, 0, 1, 0]  # 1 = Real, 0 = Fake
# }

# df = pd.DataFrame(data)

# # Features & Labels
# X = df['news']
# y = df['label']

# # Text Vectorization (Convert text -> numbers)
# vectorizer = TfidfVectorizer()
# X = vectorizer.fit_transform(X)

# # Train/Test Split
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# # Model

# model = LogisticRegression()
# model.fit(X_train, y_train)

# # Prediction
# model.fit(X, y)
# y_pred = model.predict(X)
# print("Accuracy:", accuracy_score(y, y_pred))


