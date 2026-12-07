import marimo as mo
import numpy as np
from conllu import parse_incr
import pandas as pd
import matplotlib.pyplot as plt
import os
os.environ["KERAS_BACKEND"] = "torch"
import keras
from keras import layers


#J'ai eu des problèmes à plusieurs étapes du TP,
#déjà pour vectoriser les données, nous n'avions pas encore eu à faire du padding aussi explicitement,
#il y avait bien le padding implicite de TextVectorization mais là s'est ajouté le padding de la référence,
#j'ai mis du temps à comprendre qu'il fallait bien configurer le modèle pour qu'il soit entrainé et évalué en ignorant bien le padding.
#j'ai d'ailleurs rencontré un bug lié à une version antérieure de Keras <3.8, où l'argument ignore_class=0 pour la fonction de perte fait qu'au moment du calcul du softmax, on se retrouve avec des NaN qui empêchent le calcul de la perte.
#j'aurais aimé l'avoir découvert moi même mais non c'est Sonnet 5.5 après que je me suis arraché les cheveux là-dessus
#pour le reste j'ai trouvé le TP assez agréable surtout de voir comme d'un modèle à un autre, même si les architectures sont différentes, c'est surtout la modélisation des données qui diffère.


def load_conllu(corpus_file) -> tuple[dict, list]:
    with open(corpus_file, "r") as _f:
        corpus = [sentence for sentence in parse_incr(_f)]

    X = []
    Y = []
    for sentence in corpus:
        tokens = []
        tags = []
        i = 0
        for token in sentence:
            if token["upos"] != "_":  # c'est les tokens comme "du", puisqu'ils sont décomposés
                tokens.append(token["form"])
                tags.append(token["upos"])
        X.append(" ".join(tokens))
        Y.append(tags)
    return (X, Y)


def create_textvectorizer(corpus, max_len, vocab_size=1000):
    tv = layers.TextVectorization(
        output_sequence_length=max_len,
        max_tokens=vocab_size,
        standardize=None,  # si c'est fait en amont
        split="whitespace",
        ngrams=None,
        output_mode="int",
    )
    tv.adapt(corpus)
    return tv


def encode(subcorpus, tv, encodeur, max_len):
    all_tags = []
    for sent in subcorpus[1]:
        tags = [encodeur[tag] for tag in sent[:max_len]]
        all_tags.append(tags + [0] * (max_len - len(tags)))
    return tv(subcorpus[0]), np.array(all_tags)


def create_model(max_len, voc_size, nb_classes, emb_size=32, dropout=0.5, optim="adam"):
    model = keras.Sequential([
        keras.layers.Input(shape=(max_len,)),
        keras.layers.Embedding(voc_size, emb_size, mask_zero=True),
        keras.layers.GRU(emb_size, return_sequences=True),
        keras.layers.Dropout(dropout),
        keras.layers.Dense(nb_classes, activation='softmax')
    ])
    model.compile(
        optimizer=optim,
        loss=keras.losses.SparseCategoricalCrossentropy(ignore_class=0),
        weighted_metrics=['accuracy']  # j'ai du passé de metrics à weighted_metrics
    )
    return model


def plot_history(history):
    """
        fonction d'affichage de l'évolution de l'exactitude
    """
    fig = plt.figure(figsize=(10, 6))
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Training and Validation Accuracy Over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    plt.gca()
    return fig
