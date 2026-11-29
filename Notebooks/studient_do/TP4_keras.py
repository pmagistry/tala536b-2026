import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")


@app.cell
def _():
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
    import utils_tp4 as u

    return keras, mo, plt, u


@app.cell
def _(u):
    corpus = u.data_loader("../corpus/ParisStories_2022_generationsXY.conllu")
    tv = u.create_textvectorizer(corpus, 5000)
    train, dev, test = u.stratified_split(corpus)
    return dev, test, train, tv


@app.cell
def _(dev, test, train, tv, u):
    encodeur_upos = u.build_encoder(train[1])
    encodeur_xpos = u.build_encoder(train[2])

    X_train, Y_train_upos, Y_train_xpos = u.encode(train, tv, encodeur_upos, encodeur_xpos)
    X_valid, Y_valid_upos, Y_valid_xpos = u.encode(dev, tv, encodeur_upos, encodeur_xpos)
    X_test, Y_test_upos, Y_test_xpos= u.encode(test, tv, encodeur_upos, encodeur_xpos)
    return (
        X_test,
        X_train,
        X_valid,
        Y_test_upos,
        Y_test_xpos,
        Y_train_upos,
        Y_train_xpos,
        Y_valid_upos,
        Y_valid_xpos,
        encodeur_upos,
        encodeur_xpos,
    )


@app.cell
def _(encodeur_upos, encodeur_xpos):
    upos_vocab = list(encodeur_upos.keys())
    xpos_vocab = list(encodeur_xpos.keys())
    return upos_vocab, xpos_vocab


@app.cell
def _(
    X_train,
    X_valid,
    Y_train_upos,
    Y_train_xpos,
    Y_valid_upos,
    Y_valid_xpos,
    keras,
    tv,
    u,
    upos_vocab,
    xpos_vocab,
):
    model = u.create_model_func(30, tv.get_vocabulary(), upos_vocab, xpos_vocab)

    history = model.fit(X_train, {"upos":Y_train_upos, "xpos":Y_train_xpos}, 
                       epochs=400,
                       validation_data=(X_valid, {"upos":Y_valid_upos, "xpos":Y_valid_xpos}),
                       callbacks=[keras.callbacks.EarlyStopping("val_loss", start_from_epoch=50, patience=30)])
    return history, model


@app.cell
def _(history, plt, u):
    u.plot_history(history)
    plt.show()
    return


@app.cell
def _(X_test, Y_test_upos, encodeur_upos, model, u):
    u.plot_confusion(model, X_test, Y_test_upos, encodeur_upos, task="upos")
    return


@app.cell
def _(X_test, Y_test_xpos, encodeur_xpos, model, u):
    u.plot_confusion(model, X_test, Y_test_xpos, encodeur_xpos, task="xpos")
    return


@app.cell
def _(model):
    model.summary()
    return


@app.cell
def _(model, tv, u):
    import plotly.express as px
    from umap import UMAP

    u.plot_embeddings(model, tv)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #Bibliographie

    Utilisation d'un corpus UD de [French-ParisStories](https://github.com/UniversalDependencies/UD_French-ParisStories/blob/master/not-to-release/original_split/ParisStories_2022_generationsXY.conllu) réalisé par les membres de PluriTAL. (sous licence CC BY-SA 4.0)
    """)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
