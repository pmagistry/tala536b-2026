from pathlib import Path
from conllu import parse
import json
import regex
import numpy as np
import polars as pl
import os
os.environ["KERAS_BACKEND"] = "torch"
import torch
import keras
from keras import Model, Input
from keras.layers import Embedding, LSTM, Dense, TimeDistributed
from keras.utils import pad_sequences
from keras import layers
from keras.optimizers import SGD, Adam, RMSprop

from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt


def data_loader(file:str) -> dict :
  with open(file, "r", encoding="utf-8") as f :
    data = f.read()
    phrases = parse(data)
    return {
        key: [
            [token[field] for token in phrase if isinstance(token["id"], int)]
            for phrase in phrases
        ]
        for key, field in [("text", "form"), ("upos", "upos"), ("xpos", "xpos")]
    }


def create_textvectorizer(corpus, vocab_size=1000):
  tv = layers.TextVectorization(
      output_sequence_length=30,
      max_tokens=vocab_size,
      standardize=None,  # si c'est fait en amont
      split="whitespace",
      ngrams=None,
      output_mode="int",
  )
  tv.adapt([" ".join(phrase) for phrase in corpus["text"]])
  return tv


def stratified_split(corpus, seed=42):
  """
  Retourne trois tuples : train, valid, test.
  Chaque sous-corpus contient (X, y_upos, y_xpos).
  """

  X = corpus["text"]
  y_upos = corpus["upos"]
  y_xpos = corpus["xpos"]

  x_tr, x_tmp, upos_tr, upos_tmp, xpos_tr, xpos_tmp = train_test_split(
      X, y_upos, y_xpos,
      test_size=0.30,
      random_state=seed
  )

  x_dev, x_te, upos_dev, upos_te, xpos_dev, xpos_te = train_test_split(
      x_tmp, upos_tmp, xpos_tmp,
      test_size=0.50,
      random_state=seed
  )

  return (x_tr, upos_tr, xpos_tr), (x_dev, upos_dev, xpos_dev), (x_te, upos_te, xpos_te)


def encode(subcorpus, tv, encodeur_upos, encodeur_xpos):
  X = tv([" ".join(phrase) for phrase in subcorpus[0]])

  y_upos = pad_sequences([
      [encodeur_upos.get(tag, 1) for tag in phrase]
      for phrase in subcorpus[1]
  ], maxlen=30, padding="post", truncating="post", value=0)

  y_xpos = pad_sequences([
      [encodeur_xpos.get(tag, 1) for tag in phrase]
      for phrase in subcorpus[2]
  ], maxlen=30, padding="post", truncating="post", value=0)

  return X, y_upos, y_xpos


def build_encoder(sequences):
  labels = sorted(set(
      tag
      for phrase in sequences
      for tag in phrase
      if tag != "_"
  ))

  return {
      "<PAD>": 0,
      "<UNK>": 1,
      **{label: i + 2 for i, label in enumerate(labels)}
  }


def create_model_func(nb_input, word_vocab: list[str], upos_vocab: list[str], xpos_vocab: list[str], emb_size=200, dropout=0.5, optim="adam", units=128):
  """
  Modèle séquentiel simple basé sur un LSTM
  """
  input_layer = Input(shape=(None,))

  embedding = Embedding(
    input_dim=len(word_vocab), 
    output_dim=emb_size, 
    mask_zero=True,
    name="word_embedding")(input_layer)

  lstm = LSTM(units, return_sequences=True, dropout=dropout)(embedding)

  upos_output = TimeDistributed(Dense(len(upos_vocab), activation="softmax"), name="upos")(lstm)
  xpos_output = TimeDistributed(Dense(len(xpos_vocab), activation="softmax"), name="xpos")(lstm)

  model = Model(inputs=input_layer, outputs=[upos_output, xpos_output])

  model.compile(
    optimizer=optim,
    loss={
        "upos": "sparse_categorical_crossentropy",
        "xpos": "sparse_categorical_crossentropy"
    },
    metrics={
        "upos": ["accuracy"],
        "xpos": ["accuracy"]
    }
)
  return model


def plot_history(history):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, task in zip(axes, ["upos", "xpos"]):
        ax.plot(
            history.history[f"{task}_accuracy"],
            label="Training Accuracy"
        )
        ax.plot(
            history.history[f"val_{task}_accuracy"],
            label="Validation Accuracy"
        )

        ax.set_title(f"{task.upper()} Accuracy")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy")
        ax.legend()
        ax.grid(True)

    plt.tight_layout()
    return fig


def plot_confusion(model, X_test, Y_test, labels, task="upos"):
    """
    Affiche la matrice de confusion UPOS ou XPOS.

    Y_test : tableau des étiquettes encodées
    labels : dictionnaire encodeur ou liste des étiquettes
    task : 'upos' ou 'xpos'
    """

    predictions = model.predict(X_test)

    # Récupération des prédictions de la tâche souhaitée
    index = 0 if task == "upos" else 1

    Y_pred = np.argmax(predictions[index], axis=-1)

    # Conversion des dictionnaires en liste de labels
    if isinstance(labels, dict):
        display_labels = [
            label for label, idx in sorted(
                labels.items(), key=lambda item: item[1]
            )
        ]
    else:
        display_labels = labels

    # Aplatissement des séquences
    y_true = Y_test.flatten()
    y_pred = Y_pred.flatten()

    # Suppression des positions PAD (ID = 0)
    mask = y_true != 0
    y_true = y_true[mask]
    y_pred = y_pred[mask]

    # Exclusion du PAD de la matrice
    valid_labels = list(range(1, len(display_labels)))

    m = ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        labels=valid_labels,
        display_labels=display_labels[1:],
        xticks_rotation="vertical"
    )

    plt.title(f"Confusion Matrix - {task.upper()}")
    plt.tight_layout()
    plt.show()

    return m


def plot_embeddings(model, tv):
    """
    Visualisation UMAP des embeddings lexicaux.
    """
    import plotly.express as px
    from umap import UMAP

    embedding_layer = model.get_layer("word_embedding")
    embeddings = embedding_layer.get_weights()[0]

    vocabulary = tv.get_vocabulary()

    # Exclusion des tokens spéciaux
    start = 2
    end = min(1000, len(vocabulary))

    embeddings = embeddings[start:end]
    vocabulary = vocabulary[start:end]

    if len(vocabulary) < 3:
        raise ValueError("Vocabulaire trop petit pour appliquer UMAP.")

    umap = UMAP(
        n_components=2,
        n_neighbors=min(10, len(vocabulary) - 1),
        min_dist=0.2,
        metric="cosine",
        low_memory=False,
        random_state=42
    )

    embeddings_2d = umap.fit_transform(embeddings)

    df_embeddings = pl.DataFrame({
        "x": embeddings_2d[:, 0],
        "y": embeddings_2d[:, 1],
        "word": vocabulary
    })

    fig = px.scatter(
        df_embeddings,
        x="x",
        y="y",
        text="word",
        hover_name="word",
        title="UMAP Visualization of Word Embeddings",
        labels={
            "x": "UMAP Dimension 1",
            "y": "UMAP Dimension 2"
        }
    )

    fig.update_traces(
        marker=dict(size=8, opacity=0.5),
        textposition="top center"
    )

    fig.update_layout(
        height=800,
        width=800,
        showlegend=False,
        hovermode="closest"
    )

    return fig