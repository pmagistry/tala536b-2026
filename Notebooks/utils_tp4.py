
import os
os.environ.setdefault('KERAS_BACKEND', 'torch')
import keras
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.metrics import classification_report, ConfusionMatrixDisplay


def load_data(filename):
    
    phrases, etiquettes = [], []
    mots, tags = [], []
    with open(filename, encoding='utf-8') as f:
        for numero, ligne in enumerate(f, 1):
            ligne = ligne.rstrip('\r\n')
            if not ligne.strip():
                if mots:
                    phrases.append(mots)
                    etiquettes.append(tags)
                    mots, tags = [], []
                continue
            if ligne.startswith('#'):
                continue
            colonnes = ligne.split('\t')
            # Les identifiants complexes ne sont pas des mots syntaxiques.
            if not colonnes[0].isdigit():
                continue
            # Seules FORM et UPOS sont nécessaires. Certaines lignes
            # peuvent avoir des anomalies dans les colonnes suivantes.
            if len(colonnes) < 4:
                raise ValueError(f'{filename}:{numero}: FORM ou UPOS absent')
            mots.append(colonnes[1])
            tags.append(colonnes[3])
    if mots:
        phrases.append(mots)
        etiquettes.append(tags)
    return phrases, etiquettes


def build_vocab(phrases, etiquettes):
    
    word2id = {'<PAD>': 0, '<UNK>': 1}
    for mot, _ in Counter(m for p in phrases for m in p).most_common():
        if mot not in word2id:
            word2id[mot] = len(word2id)
    # Inventaire UPOS standard, fixé indépendamment des jeux de données.
    tags = sorted('ADJ ADP ADV AUX CCONJ DET INTJ NOUN NUM PART PRON PROPN PUNCT SCONJ SYM VERB X'.split())
    tag2id = {tag: i for i, tag in enumerate(tags)}
    inconnus = set(t for seq in etiquettes for t in seq) - set(tags) - {'_'}
    if inconnus:
        raise ValueError(f'UPOS non standard : {inconnus}')
    return word2id, tag2id


def encode_data(phrases, etiquettes, word2id, tag2id):
    
    if not phrases or len(phrases) != len(etiquettes):
        raise ValueError('Corpus vide ou désaligné')
    longueur = max(map(len, phrases))
    X = np.zeros((len(phrases), longueur), dtype='int32')
    # Cible valide par défaut ; W=0 exclut le padding et les UPOS manquants.
    Y = np.zeros(X.shape, dtype='int32')
    W = np.zeros(X.shape, dtype='float32')
    for i, (mots, tags) in enumerate(zip(phrases, etiquettes)):
        if len(mots) != len(tags):
            raise ValueError(f'Phrase {i} désalignée')
        for j, (mot, tag) in enumerate(zip(mots, tags)):
            X[i, j] = word2id.get(mot, 1)
            # Une annotation manquante reste exclue de la supervision.
            if tag != '_':
                if tag not in tag2id:
                    raise ValueError(f'UPOS inconnu : {tag}')
                Y[i, j] = tag2id[tag]
                W[i, j] = 1
    return X, Y, W


def create_model(vocab_size, nb_classes, emb_size=100, hidden_size=128, dropout=0.3):
    
    inputs = keras.Input(shape=(None,), dtype='int32')
    emb = keras.layers.Embedding(vocab_size, emb_size, mask_zero=True)(inputs)
    hidden = keras.layers.LSTM(hidden_size, return_sequences=True)(emb)
    hidden = keras.layers.Dropout(dropout)(hidden)
    outputs = keras.layers.Dense(nb_classes, activation='softmax')(hidden)
    model = keras.Model(inputs, outputs)
   
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001),
                  loss=keras.losses.SparseCategoricalCrossentropy(),
                  weighted_metrics=[keras.metrics.SparseCategoricalAccuracy(name='accuracy')])
    return model


def plot_history(history):
    """Courbes d'apprentissage et de validation."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric in zip(axes, ['loss', 'accuracy']):
        ax.plot(history.history[metric], label='Train')
        ax.plot(history.history['val_' + metric], label='Dev')
        ax.set(xlabel='Époque', ylabel=metric, title=metric)
        ax.legend()
    fig.tight_layout()
    return fig


def evaluate_model(model, data, tag2id):
   
    X, Y, W = data
    scores = model.evaluate(X, Y, sample_weight=W, verbose=0, return_dict=True)
    predictions = model.predict(X, verbose=0).argmax(axis=-1)
    masque = W.astype(bool)
    vrais, predits = Y[masque], predictions[masque]
    noms = list(tag2id)
    ids = list(tag2id.values())
    rapport = classification_report(vrais, predits, labels=ids, target_names=noms, zero_division=0)
    fig, ax = plt.subplots(figsize=(11, 10))
    ConfusionMatrixDisplay.from_predictions(vrais, predits, labels=ids,
        display_labels=noms, xticks_rotation=45, cmap='Blues', ax=ax)
    fig.tight_layout()
    return scores, rapport, fig


def predict_sentence(model, mots, word2id, tag2id):
    
    if not mots:
        return []
    X = np.array([[word2id.get(mot, 1) for mot in mots]], dtype='int32')
    probs = model.predict(X, verbose=0)[0]
    id2tag = {i: tag for tag, i in tag2id.items()}
    return [(mot, id2tag[int(p.argmax())], float(p.max())) for mot, p in zip(mots, probs)]
