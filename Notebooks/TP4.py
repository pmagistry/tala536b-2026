
import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import os
    os.environ['KERAS_BACKEND'] = 'torch'
    import keras
    import marimo as mo
    from pathlib import Path
    import utils_tp5 as u

    return Path, keras, mo, u


@app.cell
def _(mo):
    mo.md("""
    Corpus utilisé: J'ai utilisé le corpus UD_Maghrebi_Arabic_French-Arabizi (NArabizi), issu du projet Universal Dependencies.

    Le corpus est réparti en trois ensembles :

    - Entraînement : 1 003 phrases.
    - Validation : 139 phrases.
    - Test : 145 phrases.

    j'ai utilisé un réseau de neurone de type LSTM.
    """)
    return


@app.cell
def _(Path, u):
   
    dossier = Path(__file__).resolve().parent / 'UD_Maghrebi_Arabic_French-Arabizi-master'
    train = u.load_data(dossier / 'qaf_arabizi-ud-train.conllu')
    dev = u.load_data(dossier / 'qaf_arabizi-ud-dev.conllu')
    test = u.load_data(dossier / 'qaf_arabizi-ud-test.conllu')
    return dev, test, train


@app.cell
def _(dev, test, train):
    
    for _nom, (_phrases, _tags) in [('train', train), ('dev', dev), ('test', test)]:
        assert len(_phrases) == len(_tags)
        assert all(len(p) == len(t) for p, t in zip(_phrases, _tags))
        print(_nom, ':', len(_phrases), 'phrases,', sum(map(len, _phrases)), 'mots')
        print('Longueur maximale :', max(map(len, _phrases)))
    print('Première phrase :', train[0][0])
    print('UPOS :', train[1][0])
    return


@app.cell
def _(train, u):
    word2id, tag2id = u.build_vocab(*train)
    print('Taille du vocabulaire :', len(word2id))
    print('Étiquettes :', tag2id)
    return tag2id, word2id


@app.cell
def _(dev, tag2id, test, train, u, word2id):

    train_data = u.encode_data(*train, word2id, tag2id)
    dev_data = u.encode_data(*dev, word2id, tag2id)
    test_data = u.encode_data(*test, word2id, tag2id)
    print('Dimensions train :', train_data[0].shape)
    print('Dimensions dev :', dev_data[0].shape)
    print('Dimensions test :', test_data[0].shape)
    return dev_data, test_data, train_data


@app.cell
def _(mo):
    
    lancer = mo.ui.run_button(label='Entraîner le LSTM')
    lancer
    return (lancer,)


@app.cell
def _(dev_data, keras, lancer, mo, tag2id, train_data, u, word2id):
    mo.stop(not lancer.value, mo.md('Clique sur le bouton pour entraîner le modèle.'))
    keras.utils.set_random_seed(42)
    model = u.create_model(len(word2id), len(tag2id))
    model.summary()
   
    early_stop = keras.callbacks.EarlyStopping(monitor='val_loss', patience=10,
                                               restore_best_weights=True)
    history = model.fit(train_data[0], train_data[1], sample_weight=train_data[2],
                        validation_data=dev_data, epochs=100, batch_size=32,
                        callbacks=[early_stop, keras.callbacks.TerminateOnNaN()], verbose=2)
    return history, model


@app.cell
def _(history, u):
    u.plot_history(history)
    return


@app.cell
def _(model, tag2id, test_data, u):
    scores, rapport, confusion = u.evaluate_model(model, test_data, tag2id)
    print('Résultats test :', scores)
    print(rapport)
    confusion
    return


@app.cell
def _(mo):
    phrase = mo.ui.text(value='ana nheb dzayer', label='Phrase segmentée :')
    phrase
    return (phrase,)


@app.cell
def _(mo, model, phrase, tag2id, u, word2id):
    
    predictions = u.predict_sentence(model, phrase.value.split(), word2id, tag2id)
    mo.ui.table([{'Mot': m, 'UPOS': t, 'Probabilité': round(p, 3)} for m, t, p in predictions])
    return


if __name__ == "__main__":
    app.run()
