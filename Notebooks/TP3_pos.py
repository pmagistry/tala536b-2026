import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # TP3 bis : étiquetage morphosyntaxique (UPOS + XPOS) avec un BiLSTM

    Mode **transducteur** : pour chaque mot en entrée, le réseau produit une étiquette en sortie
    (alors que la classification du TP3 produit une seule étiquette pour toute la séquence).

    Corpus : UD_French-ParTUT (il a des XPOS ; Sequoia, GSD et FTB n'en ont pas).
    """)
    return


@app.cell
def imports():
    import marimo as mo
    import os
    os.environ["KERAS_BACKEND"] = "torch"
    import keras
    import numpy as np
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    import utils_tp3 as u

    return ConfusionMatrixDisplay, keras, mo, plt, u


@app.cell
def _(u):
    train = u.load_conllu("../fr_partut-ud-train.conllu")
    dev = u.load_conllu("../fr_partut-ud-dev.conllu")
    test = u.load_conllu("../fr_partut-ud-test.conllu")

    SEQ_LEN = 80
    tv = u.create_textvectorizer([{'text': " ".join(w for w, _, _ in s)} for s in train], 10000, seq_length=SEQ_LEN)

    upos_list = ["<pad>"] + sorted({t for c in (train, dev, test) for s in c for _, t, _ in s})
    xpos_list = ["<pad>"] + sorted({t for c in (train, dev, test) for s in c for _, _, t in s})
    enc_upos = {t: i for i, t in enumerate(upos_list)}
    enc_xpos = {t: i for i, t in enumerate(xpos_list)}
    return (
        SEQ_LEN,
        dev,
        enc_upos,
        enc_xpos,
        test,
        train,
        tv,
        upos_list,
        xpos_list,
    )


@app.cell
def _(SEQ_LEN, dev, enc_upos, enc_xpos, test, train, tv, u):
    X_train, Yu_train, Yx_train = u.encode_ud(train, tv, enc_upos, enc_xpos, SEQ_LEN)
    X_valid, Yu_valid, Yx_valid = u.encode_ud(dev, tv, enc_upos, enc_xpos, SEQ_LEN)
    X_test, Yu_test, Yx_test = u.encode_ud(test, tv, enc_upos, enc_xpos, SEQ_LEN)
    return (
        X_test,
        X_train,
        X_valid,
        Yu_test,
        Yu_train,
        Yu_valid,
        Yx_test,
        Yx_train,
        Yx_valid,
    )


@app.cell
def _(
    SEQ_LEN,
    X_train,
    X_valid,
    Yu_train,
    Yu_valid,
    Yx_train,
    Yx_valid,
    keras,
    tv,
    u,
    upos_list,
    xpos_list,
):
    model = u.create_model_tagger(SEQ_LEN, tv.get_vocabulary(), len(upos_list), len(xpos_list))
    history = model.fit(X_train, {"upos": Yu_train, "xpos": Yx_train},
                        epochs=50, batch_size=32,
                        validation_data=(X_valid, {"upos": Yu_valid, "xpos": Yx_valid}),
                        callbacks=[keras.callbacks.EarlyStopping("val_loss", patience=5, restore_best_weights=True)])
    return (model,)


@app.cell
def _(X_test, Yu_test, Yx_test, model):
    model.evaluate(X_test, {"upos": Yu_test, "xpos": Yx_test}, return_dict=True)
    return


@app.cell
def _(ConfusionMatrixDisplay, X_test, Yu_test, model, plt, upos_list):
    _p = model.predict(X_test)[0].argmax(-1)
    _mask = X_test != 0
    _fig, _ax = plt.subplots(figsize=(10, 10))
    ConfusionMatrixDisplay.from_predictions(Yu_test[_mask], _p[_mask],
        labels=range(1, len(upos_list)), display_labels=upos_list[1:],
        xticks_rotation="vertical", ax=_ax, colorbar=False)
    _fig
    return


if __name__ == "__main__":
    app.run()
