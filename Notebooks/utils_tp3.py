from pathlib import Path
import json
import regex
import numpy as np
import polars as pl
import os
os.environ["KERAS_BACKEND"] = "torch"
import torch
import keras
from keras.models import Sequential
from keras import layers
from keras.optimizers import SGD, Adam, RMSprop

from collections import Counter
import plotly.express as px
from umap import UMAP

from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt

from gensim.models.keyedvectors import KeyedVectors
from sklearn.model_selection import train_test_split

def lower_and_filter_names(txt: str) -> str:
    """
    Fonction de prétraitement du texte
    """
    txt = regex.sub("\p{P}", " ", txt) # enlever la ponctuation
    txt = " ".join(txt.lower().split())
    for name in ["figaro", "libération", "france-info", "bfmtv", "bfm"]:
        txt = txt.replace(name, "") # supprime quelques indices trop forts
    return txt


def load_data(corpus_file="corpus/corpus-classif.json", target="catégorie") -> dict:
    """ 
    Chargement du corpus
    Retourne le corpus, les classes et un dict associant les classes à leur code.
    """
    with open(corpus_file) as _f:
        data = json.load(_f)
    corpus = [{'label': _i[target], 'text': lower_and_filter_names(_i['texte'])} for _i in data if len(_i['texte'].strip().split()) > 20 and _i[target] != '']
    classes = list(sorted({ d['label'] for d in corpus }))
    code_classes = {l:i for i, l in enumerate(classes)}
    return corpus, classes, code_classes

def read_conllu(path):
    sentences, words, tags = [], [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line.startswith("#"):
                continue
            if not line:   # finphrase
                if words:
                    sentences.append((words, tags))
                words, tags = [], []
                continue
            cols = line.split("\t")
            if "-" in cols[0] or "." in cols[0]:
                continue
            words.append(cols[1])
            tags.append(cols[3])
    if words:
        sentences.append((words, tags))
      
    return sentences

        #padding
def build_vocab(items, min_freq=1, start=2):
    keep = [x for x, c in Counter(items).most_common() if c >= min_freq]
    return {x: i + start for i, x in enumerate(keep)}

def encode_ud(sentences, word2id, tag2id, max_len=80):
    X = [[word2id.get(w, 1) for w in mots] for mots, _ in sentences]
    Y = [[tag2id[t] for t in tags] for _, tags in sentences]
    pad = lambda s: keras.utils.pad_sequences(s, maxlen=max_len, padding="post", truncating="post")
    return pad(X), pad(Y)

def create_textvectorizer(corpus, vocab_size=1000, seq_len=100):
    """Même fonction qu'avant, mais la longueur des séquences est un argument."""
    tv = layers.TextVectorization(
        output_sequence_length=seq_len,
        max_tokens=vocab_size,
        standardize=None,  # si c'est fait en amont
        split="whitespace",
        ngrams=None,
        output_mode="int",
    )
    tv.adapt([line['text'] for line in corpus])
    return tv


def stratified_split(corpus, seed=42):
    """
        retourne trois tuples: train, valid, test
        chaque sous-corpus est un tuple (X,Y)
    """
    texts = [r["text"] for r in corpus]
    y = [r["label"] for r in corpus]
    x_tr, x_tmp, y_tr, y_tmp = train_test_split(
        texts, y, test_size=0.30, stratify=y, random_state=seed
    )
    x_dev, x_te, y_dev, y_te = train_test_split(
        x_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=seed
    )
    return (x_tr, y_tr), (x_dev, y_dev), (x_te, y_te)


def encode(subcorpus, tv, encodeur):
    return tv(subcorpus[0]), np.array([encodeur[y] for y in subcorpus[1]])


def create_model_seq(nb_input, vocab: list[str], emb_size=64, nb_classes=6, dropout=0.5, optim="sgd"):
    """
        Modèle simple, "séquentiel"
    """
    voc_size = len(vocab)
    model = keras.Sequential([
        keras.layers.Input(shape=(nb_input,)),
        keras.layers.Embedding(voc_size, emb_size),
        #keras.layers.GlobalMaxPooling1D(),
        #keras.layers.Dropout(dropout),
        keras.layers.Dense(nb_classes, use_bias=False, activation='softmax')
    ])
    model.compile(
        optimizer=optim,
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy'],

    )
    return model

#nouveau model RNN : (lstm ou gru)
def create_model_func(nb_input, vocab, emb_size=64, nb_classes=6,
                      dropout=0.5, optim="adam",
                      rnn="gru",
                      bidirectional=True,
                      mask_zero=False,
                      rnn_dropout=0.2,
                      nb_blocs=2,
                      l2=1e-4,
                      w2v_file=None,
                      return_sequences=False,
                      verbose=True):

    voc_size = vocab if isinstance(vocab, int) else len(vocab)

    couches_rnn = {"lstm": layers.LSTM, "gru": layers.GRU, "rnn": layers.SimpleRNN}
    Rnn = couches_rnn[rnn]
    inputs = keras.layers.Input(shape=(nb_input,))

    emb = keras.layers.Embedding(
        voc_size, emb_size,
        mask_zero=mask_zero,
        embeddings_initializer=PretrainedInitializer(w2v_file, vocab) if w2v_file else "uniform",
        embeddings_regularizer=keras.regularizers.L2(l2) if l2 else None,
    )(inputs)

    if bidirectional:
        couche = layers.Bidirectional(
            Rnn(emb_size // 2, dropout=rnn_dropout, return_sequences=return_sequences)
        )
    else:
        couche = Rnn(emb_size, dropout=rnn_dropout, return_sequences=return_sequences)

    hidden = couche(emb)
    hidden = layers.LayerNormalization()(hidden)
    hidden = layers.Dropout(dropout)(hidden)

    for _ in range(nb_blocs):
        hidden2 = layers.Dense(emb_size, use_bias=False, activation="relu")(hidden)
        hidden = layers.Add()([hidden2, hidden])
        hidden = layers.LayerNormalization()(hidden)
        hidden = layers.Dropout(dropout)(hidden)

    out = layers.Dense(nb_classes, use_bias=False, activation="softmax")(hidden)
    model = keras.Model(inputs=inputs, outputs=out)
    model.compile(
        optimizer=optim,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    if verbose:
        model.summary()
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




def plot_confusion(model, X, Y, labels):
    preds = model.predict(X).argmax(axis=-1)

    if Y.ndim > 1:
        y_true = Y.ravel()
        y_pred = preds.ravel()
        mask = y_true != 0
        y_true = y_true[mask]
        y_pred = y_pred[mask]
        display_labels = labels[1:]
        label_indices = list(range(1, len(labels)))
    else:
        y_true = Y
        y_pred = preds
        display_labels = labels
        label_indices = list(range(len(labels)))

    fig, ax = plt.subplots(figsize=(10, 10))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred,
        labels=label_indices,
        display_labels=display_labels,
        xticks_rotation="vertical",
        ax=ax,
        colorbar=False
    )
    plt.show()



def plot_embeddings(model, vocab, layer_idx=1, n_min=100, n_max=1000):
    """
        affichage interactif de plongements lexicaux
        va chercher les plongements à la `layer_idx`-eme couche du modèle
    """
    
    embedding_layer = model.layers[layer_idx]
    embeddings = embedding_layer.get_weights()[0]

    # Gestion du dictionnaire word2id (nouvel exercice) ou de tv (ancien exercice)
    if isinstance(vocab, dict):
        vocabulary = ["[PAD]", "[UNK]"] + [w for w, idx in sorted(vocab.items(), key=lambda x: x[1])]
    else:
        vocabulary = vocab.get_vocabulary()

    # Sécurité si le vocabulaire est plus petit que n_max
    n_max = min(n_max, len(vocabulary), len(embeddings))

    # Calcul UMAP uniquement sur les mots affichés (beaucoup plus rapide)
    umap = UMAP(n_components=2, n_neighbors=10, min_dist=0.2, metric='cosine', low_memory=False)
    embeddings_2d = umap.fit_transform(embeddings[n_min:n_max])

    df_embeddings = pl.DataFrame({
        'x': embeddings_2d[:, 0],
        'y': embeddings_2d[:, 1],
        'word': vocabulary[n_min:n_max]
    })

    fig = px.scatter(
        df_embeddings,
        x='x',
        y='y',
        text='word',
        title='UMAP Visualization of Embeddings',
        labels={'x': 'UMAP Dimension 1', 'y': 'UMAP Dimension 2'},
        hover_name='word'
    )

    fig.update_traces(
        marker=dict(size=8, opacity=0.5),
        textposition='top center'
    )

    fig.update_layout(
        height=800,
        width=800,
        showlegend=False,
        hovermode='closest'
    )

    return fig




# keras.layers.Embedding(voc_size, 
#                                emb_size,
#                                embeddings_initializer=u.PretrainedInitializer(
#                                    "frWac_non_lem_no_postag_no_phrase_200_cbow_cut100.bin", 
#                                    vocab
#                                ),
#                                # embeddings_regularizer=keras.regularizers.L1L2(),
#                                # embeddings_constraint=keras.constraints.MinMaxNorm(),
#                                trainable=True
#
#                               )



class PretrainedInitializer(keras.initializers.Initializer):
    """
        classe qui permet d'initialiser des Embeddings avec un fichier
        binaire au format word2vec
        (voir ci-dessus pour son utilisation)
    """

    def __init__(self, data_file: str, vocab: list[str]):
        self.data_file = data_file
        self.vocab = vocab
        self.w2v = KeyedVectors.load_word2vec_format(data_file, binary=True, unicode_errors='ignore')


    def __call__(self, shape, dtype=None):
        weights = keras.initializers.GlorotUniform()(shape, dtype)
        for i, w in enumerate(self.vocab):
            if w in self.w2v:
                weights[i] = torch.tensor(self.w2v[w])
        return weights


    #def get_config(self):  # To support serialization
    #  return {'data_file': self.data_file, 'vocab': self.vocab}


def scheduler(epoch, lr):
    if epoch < 150:
        return (0.0001 * (epoch+1)/ 50)
    elif epoch < 150:
        return 0.0001
    else:
        return 0.0001 * (200-epoch) / 50

     #callbacks=[keras.callbacks.LearningRateScheduler(scheduler)]

