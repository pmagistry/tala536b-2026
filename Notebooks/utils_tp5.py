import os
os.environ["KERAS_BACKEND"] = "torch"
from collections import Counter
import keras


def read_conllu(path, tag="upos"):
    col = {"upos": 3, "xpos": 4}[tag]
    X, Y = [], []
    mots, tags = [], []
    with open(path, encoding="utf-8") as f:
        for ligne in f:
            ligne = ligne.rstrip("\n")
            if ligne.startswith("#"):
                continue
            if not ligne:
                if mots:
                    X.append(mots)
                    Y.append(tags)
                mots, tags = [], []
                continue
            champs = ligne.split("\t")
            if "-" in champs[0] or "." in champs[0]:
                continue
            mots.append(champs[1])
            tags.append(champs[col])
    if mots:
        X.append(mots)
        Y.append(tags)
    return X, Y


def build_word_vocab(X, min_freq=2):
    """mot -> entier ; 0 = padding, 1 = mot inconnu"""
    compteur = Counter(mot for phrase in X for mot in phrase)
    vocab = {"<pad>": 0, "<unk>": 1}
    for mot, freq in compteur.items():
        if freq >= min_freq:
            vocab[mot] = len(vocab)
    return vocab


def build_tag_vocab(*listes_Y):
    """étiquette -> entier ; 0 = padding"""
    tags = sorted({t for Y in listes_Y for phrase in Y for t in phrase})
    vocab = {"<pad>": 0}
    for t in tags:
        vocab[t] = len(vocab)
    return vocab


def encode(sequences, vocab, unk=1):
    return [[vocab.get(x, unk) for x in phrase] for phrase in sequences]


def padding(sequences, max_len):
    return keras.utils.pad_sequences(
        sequences, maxlen=max_len, padding="post", truncating="post", value=0
    )

def build_model(couche, vocab_size, nb_tags, max_len, emb_size=100, units=64):
    """couche : "rnn", "lstm" ou "gru" ; seule cette couche change d'un modèle à l'autre"""
    rnn = {"rnn": keras.layers.SimpleRNN,
           "lstm": keras.layers.LSTM,
           "gru": keras.layers.GRU}[couche]
    model = keras.Sequential([
        keras.layers.Input(shape=(max_len,)),
        keras.layers.Embedding(vocab_size, emb_size, mask_zero=True),  
        rnn(units, return_sequences=True), # une sortie par mot
        keras.layers.Dense(nb_tags, activation="softmax"),   # appliquée à chaque mot
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def exactitude_mots(model, X, Y):
    """exactitude par mot, sans compter le padding"""
    pred = model.predict(X, verbose=0).argmax(axis=-1)
    masque = Y != 0
    return float((pred[masque] == Y[masque]).mean())