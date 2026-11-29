import numpy as np
import keras
from keras import layers
from datasets import load_dataset


def load_corpus(subset="ko_gsd"):
    ds = load_dataset("universal-dependencies/universal_dependencies", subset)

    train = (ds["train"]["tokens"], ds["train"]["upos"])
    dev = (ds["dev"]["tokens"], ds["dev"]["upos"])
    test = (ds["test"]["tokens"], ds["test"]["upos"])

    # récupérer tous les upos de mon corpus
    #tags = sorted({tag for sent in train[1] for tag in sent})
    # numéroter chaque upos et ajouter un indice réservé au padding
    #encodeur = {tag : i + 1 for i, tag in enumerate(tags)}

    return train, dev, test#, encodeur


def create_textvectorizer(sequences, vocab_size=1000, max_len=50):
    tv = layers.TextVectorization(
        output_sequence_length=max_len,
        max_tokens=vocab_size,
        standardize=None,
        split="whitespace",
        output_mode="int",
    )
    # reconstituer chaque phrase de mon corpus en liant les tokens entre eux
    sents = [" ".join(token.replace(" ", "_") for token in sent) for sent in sequences]
    tv.adapt(sents)
    return tv


def encode(subcorpus, tv_x, tv_y):
    sents_x = [" ".join(token.replace(" ", "_") for token in sent) for sent in subcorpus[0]]
    sents_y = [" ".join(sent) for sent in subcorpus[1]]
    return tv_x(sents_x), tv_y(sents_y)


def create_model_simple(nb_input, vocab: list[str], emb_size=200, rnn_units=64, nb_classes=18, dropout=0.5, optim="adam"):
    voc_size = len(vocab)
    model = keras.Sequential([
        keras.layers.Input(shape=(nb_input,)),
        keras.layers.Embedding(voc_size, emb_size, mask_zero=True),
        keras.layers.SimpleRNN(rnn_units, return_sequences=True),
        keras.layers.Dropout(dropout),
        keras.layers.Dense(nb_classes, activation="softmax"),
    ])
    model.compile(
        optimizer=optim,
        loss='sparse_categorical_crossentropy',
        metrics=['sparse_categorical_accuracy'],

    )
    return model


def create_model_bidirectional(nb_input, vocab: list[str], emb_size=200, rnn_units=64, nb_classes=18, dropout=0.5, optim="adam"):
    voc_size = len(vocab)
    model = keras.Sequential([
        keras.layers.Input(shape=(nb_input,)),
        keras.layers.Embedding(voc_size, emb_size, mask_zero=True),
        keras.layers.Bidirectional(keras.layers.SimpleRNN(rnn_units, return_sequences=True)),
        keras.layers.Dropout(dropout),
        keras.layers.Dense(nb_classes, activation="softmax"),
    ])
    model.compile(
        optimizer=optim,
        loss='sparse_categorical_crossentropy',
        metrics=['sparse_categorical_accuracy'],

    )
    return model


def create_model_lstm(nb_input, vocab: list[str], emb_size=200, rnn_units=64, nb_classes=18, dropout=0.5, optim="adam"):
    voc_size = len(vocab)
    model = keras.Sequential([
        keras.layers.Input(shape=(nb_input,)),
        keras.layers.Embedding(voc_size, emb_size, mask_zero=True),
        keras.layers.LSTM(rnn_units, return_sequences=True),
        keras.layers.Dropout(dropout),
        keras.layers.Dense(nb_classes, activation="softmax"),
    ])
    model.compile(
        optimizer=optim,
        loss='sparse_categorical_crossentropy',
        metrics=['sparse_categorical_accuracy'],

    )
    return model


def create_model_gru(nb_input, vocab: list[str], emb_size=200, rnn_units=64, nb_classes=18, dropout=0.5, optim="adam"):
    voc_size = len(vocab)
    model = keras.Sequential([
        keras.layers.Input(shape=(nb_input,)),
        keras.layers.Embedding(voc_size, emb_size, mask_zero=True),
        keras.layers.GRU(rnn_units, return_sequences=True),
        keras.layers.Dropout(dropout),
        keras.layers.Dense(nb_classes, activation="softmax"),
    ])
    model.compile(
        optimizer=optim,
        loss='sparse_categorical_crossentropy',
        metrics=['sparse_categorical_accuracy'],

    )
    return model