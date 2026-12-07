import marimo

__generated_with = "0.26.1"
app = marimo.App(layout_file="layouts/TP4.slides.json")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    J'ai eu des problèmes à plusieurs étapes du TP.

    Déjà pour vectoriser les données, nous n'avions pas encore eu à faire du padding aussi explicitement.
    Il y avait bien le padding implicite de TextVectorization mais là s'est ajouté le padding de la référence,
    J'ai mis du temps à comprendre qu'il fallait bien configurer le modèle pour qu'il soit entrainé et évalué en ignorant bien le padding.

    J'ai d'ailleurs rencontré un bug lié à une version antérieure de Keras <3.8, où l'argument ignore_class=0 pour la fonction de perte fait qu'au moment du calcul du softmax, on se retrouve avec des NaN qui empêchent le calcul de la perte.
    J'aurais aimé l'avoir découvert moi même mais non c'est Sonnet 5.5 après que je me suis arraché les cheveux là-dessus.

    Pour le reste j'ai trouvé le TP assez agréable surtout de voir comme d'un modèle à un autre, même si les architectures sont différentes, c'est surtout la modélisation des données qui diffère.
    """)


@app.cell
def _():
    import os
    os.environ["KERAS_BACKEND"] = "torch"
    import keras
    from keras import layers
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import utils_tp4 as u

    return keras, np, pd, plt, u


@app.cell
def _(np):
    labels = np.array(["<PAD>", "ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN", "NUM", "PART", "PRON", "PROPN", "PUNCT", "SCONJ", "SYM", "VERB", "X"])
    encodeur = {p: i for i, p in enumerate(labels)}
    return encodeur, labels


@app.cell
def _(u):
    train = u.load_conllu("../data/fr_rhapsodie-ud-train.conllu")
    dev = u.load_conllu("../data/fr_rhapsodie-ud-dev.conllu")
    test = u.load_conllu("../data/fr_rhapsodie-ud-test.conllu")
    return dev, test, train


@app.cell
def _(train, u):
    #max_len = max([len(s) for s in train[0]])
    max_len = 16
    tv = u.create_textvectorizer(train[0], max_len, 5000)
    return max_len, tv


@app.cell
def _(dev, encodeur, max_len, test, train, tv, u):
    X_train, Y_train = u.encode(train, tv, encodeur, max_len)
    X_dev, Y_dev = u.encode(dev, tv, encodeur, max_len)
    X_test, Y_test = u.encode(test, tv, encodeur, max_len)
    return X_dev, X_test, X_train, Y_dev, Y_test, Y_train


@app.cell
def _(X_dev, X_train, Y_dev, Y_train, keras, labels, max_len, tv, u):
    model = u.create_model(max_len, tv.vocabulary_size(), nb_classes=len(labels))
    history = model.fit(
        X_train, Y_train,
        sample_weight=(Y_train != 0).astype("float32"),
        validation_data=(X_dev, Y_dev, (Y_dev != 0).astype("float32")),
        epochs=50,
        callbacks=[keras.callbacks.EarlyStopping(
            "val_accuracy", start_from_epoch=10, patience=15,
            restore_best_weights=True)]
    )
    return history, model


@app.cell
def _(history, plt, u):
    u.plot_history(history)
    plt.show()


@app.cell
def _(X_test, Y_test, model):
    model.evaluate(X_test, Y_test, sample_weight=(Y_test != 0).astype("float32"))


@app.cell
def _(X_test, Y_test, labels, model, pd, test):
    sents = test[0][:3]
    hyps = labels[model.predict(X_test[:3]).argmax(axis=-1)]
    refs = labels[Y_test[:3]]

    df = pd.DataFrame(
        [
            (sent_id, word, h, r)
            for sent_id, (sent, hyp, ref) in enumerate(zip(sents, hyps, refs))
            for word, h, r in zip(sent.split(), hyp, ref)
        ],
        columns=["sent_id", "word", "hyp", "ref"],
    )
    return (df,)


@app.cell
def _(df):
    print(df)


@app.cell
def _(model):
    model.summary()


if __name__ == "__main__":
    app.run()
