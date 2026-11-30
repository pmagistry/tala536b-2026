import marimo

__generated_with = "0.25.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    from pathlib import Path
    from collections import Counter
    import numpy as np
    import matplotlib.pyplot as plt
    import utils_tp5 as u
    import importlib
    importlib.reload(u)
    return Counter, Path, np, u


@app.cell
def _(Path, u):
    TAG = "xpos"
    DATA = Path("Data")
    X_train, Y_train = u.read_conllu(DATA / "en_ewt-ud-train.conllu", TAG)
    X_dev, Y_dev = u.read_conllu(DATA / "en_ewt-ud-dev.conllu", TAG)
    X_test, Y_test = u.read_conllu(DATA / "en_ewt-ud-test.conllu", TAG)
    print(len(X_train), len(X_dev), len(X_test))
    return X_dev, X_test, X_train, Y_dev, Y_test, Y_train


@app.cell
def _(Counter, X_train, Y_train, np):
    print(list(zip(X_train[0], Y_train[0])))
    print(Counter(t for phrase in Y_train for t in phrase).most_common())
    longueurs = [len(p) for p in X_train]
    print("longueur max :", max(longueurs), "| 99e percentile :", int(np.percentile(longueurs, 99)))
    return


@app.cell
def _(X_dev, X_test, X_train, Y_dev, Y_test, Y_train, u):
    word_to_num = u.build_word_vocab(X_train)
    tag_to_num = u.build_tag_vocab(Y_train, Y_dev, Y_test)

    max_len = 100

    X_train_pad = u.padding(u.encode(X_train, word_to_num), max_len)
    X_dev_pad = u.padding(u.encode(X_dev, word_to_num), max_len)
    X_test_pad = u.padding(u.encode(X_test, word_to_num), max_len)
    Y_train_pad = u.padding(u.encode(Y_train, tag_to_num, unk=0), max_len)
    Y_dev_pad = u.padding(u.encode(Y_dev, tag_to_num, unk=0), max_len)
    Y_test_pad = u.padding(u.encode(Y_test, tag_to_num, unk=0), max_len)

    print(X_train_pad.shape, Y_train_pad.shape, len(word_to_num), len(tag_to_num))
    return (
        X_dev_pad,
        X_test_pad,
        X_train_pad,
        Y_dev_pad,
        Y_test_pad,
        Y_train_pad,
        max_len,
        tag_to_num,
        word_to_num,
    )


@app.cell
def _(max_len, tag_to_num, u, word_to_num):
    model = u.build_model("rnn", len(word_to_num), len(tag_to_num), max_len)
    model.summary()
    return (model,)


@app.cell
def _(X_dev_pad, X_train_pad, Y_dev_pad, Y_train_pad, model):
    history = model.fit(
        X_train_pad, Y_train_pad,
        validation_data=(X_dev_pad, Y_dev_pad),
        epochs=10,
        batch_size=32,
    )
    return


@app.cell
def _(X_test_pad, Y_test_pad, model, u):
    print("exactitude test :", u.exactitude_mots(model, X_test_pad, Y_test_pad))
    return


@app.cell
def _(
    X_dev_pad,
    X_test_pad,
    X_train_pad,
    Y_dev_pad,
    Y_test_pad,
    Y_train_pad,
    max_len,
    tag_to_num,
    u,
    word_to_num,
):
    resultats = {}
    historiques = {}

    for couche in ["rnn", "lstm", "gru"]:
        m = u.build_model(couche, len(word_to_num), len(tag_to_num), max_len)
        historiques[couche] = m.fit(
            X_train_pad, Y_train_pad,
            validation_data=(X_dev_pad, Y_dev_pad),
            epochs=10,
            batch_size=32,
            verbose=2,  
        )
        resultats[couche] = u.exactitude_mots(m, X_test_pad, Y_test_pad)

    print(resultats)
    return


if __name__ == "__main__":
    app.run()
