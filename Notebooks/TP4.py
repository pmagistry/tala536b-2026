import marimo

__generated_with = "0.25.0"
app = marimo.App(width="medium")


@app.cell
def imports():
    import keras

    import utils_tp4 as u

    return (u,)


@app.cell
def _(u):
    import importlib
    importlib.reload(u)
    return


@app.cell
def _(u):
    train, dev, test = u.load_corpus()
    tv_x = u.create_textvectorizer(train[0], 5000)
    tv_y = u.create_textvectorizer(train[1], 50)
    return dev, test, train, tv_x, tv_y


@app.cell
def _(dev, test, train, tv_x, tv_y, u):
    X_train, Y_train = u.encode(train, tv_x, tv_y)
    X_valid, Y_valid = u.encode(dev, tv_x, tv_y)
    X_test, Y_test = u.encode(test, tv_x, tv_y)
    return X_test, X_train, X_valid, Y_test, Y_train, Y_valid


@app.cell
def _(X_train, X_valid, Y_train, Y_valid, tv_x, tv_y, u):
    model = u.create_model_gru(
        nb_input=50,
        vocab=tv_x.get_vocabulary(),
        nb_classes=tv_y.vocabulary_size()
    )

    history = model.fit(X_train, Y_train,
                        validation_data=(X_valid, Y_valid),
                        epochs = 10
    )
    return (model,)


@app.cell
def _(X_test, Y_test, model):
    test_loss, test_acc = model.evaluate(X_test, Y_test)
    print(f"Test accuracy : {test_acc:.4f}")
    return


if __name__ == "__main__":
    app.run()
