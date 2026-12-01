import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import utils_tp3 as u
    import torch
    import keras
    import numpy as np
    import matplotlib.pyplot as plt

    return keras, plt, u


@app.cell
def _(u):
    corpus, labels, encodeur = u.load_data()

    train, dev, test = u.stratified_split(corpus)

    tv = u.create_textvectorizer(corpus, 5000)

    X_train, Y_train = u.encode(train, tv, encodeur)
    X_valid, Y_valid = u.encode(dev, tv, encodeur)
    X_test, Y_test = u.encode(test, tv, encodeur)

    print("Nombre de textes :", len(corpus))
    print("Entraînement :", len(X_train))
    print("Validation :", len(X_valid))
    print("Test :", len(X_test))
    return X_test, X_train, X_valid, Y_test, Y_train, Y_valid, labels, tv


@app.cell
def _(keras, labels, tv, u):
    keras.utils.set_random_seed(42)

    model_es = u.create_model_func(
        nb_input=30,
        vocab=tv.get_vocabulary(),
        emb_size=200,
        nb_classes=len(labels),
        dropout=0.5,
        optim="adam"
    )

    model_es.summary()
    return (model_es,)


@app.cell
def _(X_train, X_valid, Y_train, Y_valid, keras, model_es):
    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        start_from_epoch=5,
        patience=5,
        restore_best_weights=True,
        verbose=1
    )

    history_es = model_es.fit(
        X_train,
        Y_train,
        epochs=30,
        batch_size=32,
        validation_data=(X_valid, Y_valid),
        callbacks=[early_stopping]
    )
    return (history_es,)


@app.cell
def _(history_es, plt, u):
    u.plot_history(history_es)
    plt.show()
    return


@app.cell
def _(X_test, Y_test, model_es):
    test_loss_es, test_accuracy_es = model_es.evaluate(
        X_test,
        Y_test,
        batch_size=1
    )

    print("Loss sur le test :", test_loss_es)
    print("Accuracy sur le test :", round(test_accuracy_es * 100, 2), "%")
    return

@app.cell
def _(X_test, Y_test, labels, model_es, plt, u):
    u.plot_confusion(model_es, X_test, Y_test, labels)
    plt.show()
    return


if __name__ == "__main__":
    app.run()
