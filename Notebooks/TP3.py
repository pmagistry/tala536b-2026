import marimo

__generated_with = "0.25.0"
app = marimo.App(width="medium")


@app.cell
def imports():
    import marimo as mo
    import numpy as np
    from sklearn.metrics import ConfusionMatrixDisplay
    import matplotlib.pyplot as plt

    import regex
    import os
    import json
    import random
    os.environ["KERAS_BACKEND"] = "torch"
    import keras
    from sklearn.model_selection import train_test_split
    import utils_tp3 as u

    return keras, mo, np, plt, u


@app.cell
def _(u):
    ud_train = u.read_conllu("corpus/esp_ancora_ud/es_ancora-ud-train.conllu")
    print(len(ud_train))
    print(ud_train[0])
    return (ud_train,)


@app.cell
def _(np, ud_train):
    print(ud_train[0])

    longueurs = [len(mots) for mots, _ in ud_train]
    print(max(longueurs), sum(longueurs) / len(longueurs))
    print(np.percentile(longueurs, [50, 90, 95, 99]))

    tags = sorted({t for _, ts in ud_train for t in ts})
    print(len(tags), tags)
    return


@app.cell
def _(u, ud_train):
    ud_dev  = u.read_conllu("corpus/esp_ancora_ud/es_ancora-ud-dev.conllu")
    ud_test = u.read_conllu("corpus/esp_ancora_ud/es_ancora-ud-test.conllu")

    word2id = u.build_vocab((w for mots, _ in ud_train for w in mots), min_freq=2)
    tag2id  = u.build_vocab((t for _, tags in ud_train for t in tags), start=1)

    X_tr, Y_tr = u.encode_ud(ud_train, word2id, tag2id)
    X_dv, Y_dv = u.encode_ud(ud_dev,   word2id, tag2id)
    X_te, Y_te = u.encode_ud(ud_test,  word2id, tag2id)
    return X_dv, X_te, X_tr, Y_dv, Y_te, Y_tr, tag2id, word2id


@app.cell
def _(tag2id, u, word2id):
    MAX_LEN = 80
    nb_mots = len(word2id) + 2
    nb_tags = len(tag2id) + 1

    model1= u.create_model_func(
        MAX_LEN,
        len(word2id) + 2,
        nb_classes=len(tag2id) + 1,
        emb_size=64,
        rnn="lstm",
        bidirectional=True,
        nb_blocs=1,
        return_sequences=True,
    )
    return (model1,)


@app.cell
def _(X_dv, X_tr, Y_dv, Y_tr, keras, model1):
    history = model1.fit(X_tr, Y_tr,
                        batch_size=100,
                        epochs=5,
                        validation_data=(X_dv, Y_dv),
                        callbacks=[keras.callbacks.EarlyStopping("val_accuracy", start_from_epoch=20, patience=30,
                                  restore_best_weights=True)])
    return (history,)


@app.cell
def _(history, np):
    va = history.history["val_accuracy"]
    print(max(va), np.argmax(va) + 1, len(va))
    return


@app.cell
def _(history, plt, u):
    u.plot_history(history)
    plt.show()
    return


@app.cell
def _(X_te, Y_te, model1):
    model1.evaluate(X_te, Y_te, batch_size=1)
    return


@app.cell
def _():
    labels={"PAD":"0",'ADJ':"1", 'ADP':"2", 'ADV':"3", 'AUX':"4", 'CCONJ':"5", 'DET':"6", 'INTJ':"7", 'NOUN':"8", 'NUM':"9", 'PRON':"10", 'PROPN':"11", 'PUNCT':"12", 'SCONJ':"13", 'SYM':"14", 'VERB':"15", 'X':"16"}
    return (labels,)


@app.cell
def matrice_de_confusion(X_te, Y_te, labels, model1, u):
    labels_list = [k for k, v in sorted(labels.items(), key=lambda item: item[1])]

    u.plot_confusion(model1, X_te, Y_te, labels_list)
    return


@app.cell
def _(model1):
    model1.summary()
    return


@app.cell
def _(model1, u, word2id):
    fig = u.plot_embeddings(model1, word2id)
    fig.show()
    return


@app.cell
def _(keras, mo, model1):
    keras.utils.plot_model(model1, show_dtype=True, show_shapes=True, show_layer_names=True, show_layer_activations=True)
    mo.image("./model.png")
    return


if __name__ == "__main__":
    app.run()
