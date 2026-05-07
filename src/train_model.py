import pandas as pd
import tensorflow as tf
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer

# load dataset
df = pd.read_csv("../data/final_dataset_small.csv")

# create text column
df["text"] = df.astype(str).apply(" ".join, axis=1)

X = df["text"]
y = df["label"]

# TF-IDF vectorizer
vectorizer = TfidfVectorizer(
    max_features=1000,
    ngram_range=(1,2)   
)

X = vectorizer.fit_transform(X).toarray()

joblib.dump(vectorizer,"../models/vectorizer.pkl")

# encode labels
encoder = LabelEncoder()
y = encoder.fit_transform(y)

joblib.dump(encoder,"../models/label_encoder.pkl")

# train test split
X_train,X_test,y_train,y_test = train_test_split(
    X,y,test_size=0.2,random_state=42
)

feature_count = X_train.shape[1]

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(feature_count,)),
    tf.keras.layers.Dense(128,activation="relu"),
    tf.keras.layers.Dense(64,activation="relu"),
    tf.keras.layers.Dense(len(set(y)),activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=32,
    validation_data=(X_test,y_test)
)

model.save("../models/cnn_model.h5")

print("Model trained successfully")