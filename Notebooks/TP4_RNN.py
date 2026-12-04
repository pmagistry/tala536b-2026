import marimo

__generated_with = "0.19.0"
app = marimo.App(width="medium")

@app.cell
def _():
    import os

    os.environ["KERAS_BACKEND"] = "torch"

    import keras
    import numpy as np
    import marimo as mo

    from sklearn.metrics import accuracy_score, classification_report

    return (
        accuracy_score,
        classification_report,
        keras,
        mo,
        np,
        os,
    )

@app.cell
def _(os):

    def read_conllu(corpus_path):
        phrases = []
        phrase_actuelle = []

        with open(corpus_path, "r", encoding="utf-8") as fichier:
            for ligne in fichier:

                ligne = ligne.strip()

                if not ligne:
                    if phrase_actuelle:
                        phrases.append(phrase_actuelle)
                        phrase_actuelle = []
                    continue

                if ligne.startswith("#"):
                    continue

                champs = ligne.split("\t")

                if len(champs) != 10:
                    continue

                identifiant = champs[0]

                if "-" in identifiant or "." in identifiant:
                    continue

                mot = champs[1]
                etiquette = champs[3]

                phrase_actuelle.append((mot, etiquette))

            if phrase_actuelle:
                phrases.append(phrase_actuelle)

        return phrases

    return (read_conllu,)

@app.cell
def _(read_conllu):

    chemin_train = "./corpus_ud/fr_train.conllu"
    chemin_dev = "./corpus_ud/fr_dev.conllu"
    chemin_test = "./corpus_ud/fr_test.conllu"

    train = read_conllu(chemin_train)
    dev = read_conllu(chemin_dev)
    test = read_conllu(chemin_test)

    print("Nombre de phrases dans le train :", len(train))
    print("Nombre de phrases dans le dev :", len(dev))
    print("Nombre de phrases dans le test :", len(test))

    return dev, test, train

@app.cell
def _(train):

    vocabulaire = {"<PAD>": 0, "<UNK>": 1}

    for phrase in train:
        for mot, etiquette in phrase:
            if mot not in vocabulaire:
                vocabulaire[mot] = len(vocabulaire)

    print("Taille du vocabulaire :", len(vocabulaire))

    return (vocabulaire,)

@app.cell
def _(train):

    etiquettes = sorted({
        etiquette
        for phrase in train
        for mot, etiquette in phrase
    })

    etiquette_vers_id = {
        etiquette: i
        for i, etiquette in enumerate(etiquettes)
    }

    print("Nombre d'étiquettes UPOS :", len(etiquettes))
    print("Étiquettes :", etiquettes)

    return etiquette_vers_id, etiquettes

@app.cell
def _(dev, etiquette_vers_id, test, train, vocabulaire):

    MAX_LEN = 150

    def encoder_corpus(corpus):

        X = []
        Y = []

        for phrase in corpus:

            phrase = phrase[:MAX_LEN]

            sequence_mots = []
            sequence_etiquettes = []

            for mot, etiquette in phrase:

                id_mot = vocabulaire.get(mot, 1)
                sequence_mots.append(id_mot)

                id_etiquette = etiquette_vers_id[etiquette]
                sequence_etiquettes.append(id_etiquette)

            X.append(sequence_mots)
            Y.append(sequence_etiquettes)

        return X, Y

    X_train_liste, Y_train_liste = encoder_corpus(train)
    X_dev_liste, Y_dev_liste = encoder_corpus(dev)
    X_test_liste, Y_test_liste = encoder_corpus(test)

    def padding_sequences(X, Y):

        X_padded = []
        Y_padded = []
        weights = []

        for sequence_mots, sequence_etiquettes in zip(X, Y):

            longueur = len(sequence_mots)

            sequence_mots = sequence_mots + [0] * (MAX_LEN - longueur)
            sequence_etiquettes = (
                sequence_etiquettes + [0] * (MAX_LEN - longueur)
            )

            poids = [1] * longueur + [0] * (MAX_LEN - longueur)

            X_padded.append(sequence_mots)
            Y_padded.append(sequence_etiquettes)
            weights.append(poids)

        return (
            np.array(X_padded),
            np.array(Y_padded),
            np.array(weights)
        )

    X_train, Y_train, weights_train = padding_sequences(
        X_train_liste, Y_train_liste
    )

    X_dev, Y_dev, weights_dev = padding_sequences(
        X_dev_liste, Y_dev_liste
    )

    X_test, Y_test, weights_test = padding_sequences(
        X_test_liste, Y_test_liste
    )

    print("Dimensions de X_train :", X_train.shape)
    print("Dimensions de Y_train :", Y_train.shape)
    print("Dimensions de X_dev :", X_dev.shape)
    print("Dimensions de X_test :", X_test.shape)

    return (
        X_dev,
        X_test,
        X_train,
        Y_dev,
        Y_test,
        Y_train,
        weights_dev,
        weights_test,
        weights_train,
    )

@app.cell
def _(keras, vocabulaire, etiquettes):

    def construire_modele(type_reseau):

        entrees = keras.layers.Input(shape=(None,))

        x = keras.layers.Embedding(
            input_dim=len(vocabulaire),
            output_dim=64,
            mask_zero=True
        )(entrees)

        if type_reseau == "RNN":

            x = keras.layers.SimpleRNN(
                64,
                return_sequences=True
            )(x)

        elif type_reseau == "LSTM":

            x = keras.layers.LSTM(
                64,
                return_sequences=True
            )(x)

        elif type_reseau == "GRU":

            x = keras.layers.GRU(
                64,
                return_sequences=True
            )(x)

        sorties = keras.layers.Dense(
            len(etiquettes),
            activation="softmax"
        )(x)

        modele = keras.Model(
            inputs=entrees,
            outputs=sorties
        )

        modele.compile(
            optimizer="adam",
            loss=keras.losses.SparseCategoricalCrossentropy(),
            weighted_metrics=[
                keras.metrics.SparseCategoricalAccuracy()
            ]
        )

        return modele

    return (construire_modele,)

@app.cell
def _(
    X_dev,
    X_train,
    Y_dev,
    Y_train,
    construire_modele,
    keras,
    weights_dev,
    weights_train,
):

    resultats = {}
    modeles = {}

    for nom_modele in ["RNN", "LSTM", "GRU"]:

        print("\n" + "=" * 40)
        print("Entraînement du modèle :", nom_modele)
        print("=" * 40)

        keras.utils.set_random_seed(42)

        modele_entraine = construire_modele(nom_modele)

        historique = modele_entraine.fit(
            X_train,
            Y_train,
            sample_weight=weights_train,
            validation_data=(
                X_dev,
                Y_dev,
                weights_dev
            ),
            epochs=10,
            batch_size=32,
            callbacks=[
                keras.callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=2,
                    restore_best_weights=True
                )
            ]
        )

        modeles[nom_modele] = modele_entraine
        resultats[nom_modele] = historique

    return modeles, resultats

@app.cell
def _(
    X_test,
    Y_test,
    accuracy_score,
    classification_report,
    etiquettes,
    modeles,
    np,
    weights_test,
):

    scores = {}

    for nom_modele_eval, modele_eval in modeles.items():

        print("\n" + "=" * 40)
        print("Évaluation du modèle :", nom_modele_eval)
        print("=" * 40)

        perte, accuracy = modele_eval.evaluate(
            X_test,
            Y_test,
            sample_weight=weights_test,
            verbose=0
        )

        predictions = modele_eval.predict(X_test, verbose=0)

        predictions_classes = np.argmax(
            predictions,
            axis=-1
        )

        masque = weights_test == 1

        y_reel = Y_test[masque]
        y_predit = predictions_classes[masque]

        accuracy_tokens = accuracy_score(
            y_reel,
            y_predit
        )

        scores[nom_modele_eval] = {
            "loss": perte,
            "accuracy": accuracy_tokens
        }

        print("Loss :", perte)
        print("Accuracy :", accuracy_tokens)

        print("\nRapport de classification :")

        print(
            classification_report(
                y_reel,
                y_predit,
                labels=range(len(etiquettes)),
                target_names=etiquettes,
                zero_division=0
            )
        )

    return (scores,)

@app.cell
def _(scores):

    print("Comparaison des performances :\n")

    for nom_modele_comparaison, score in scores.items():

        print(
            f"{nom_modele_comparaison} : "
            f"accuracy = {score['accuracy']:.4f} | "
            f"loss = {score['loss']:.4f}"
        )

    meilleur_modele = max(
        scores,
        key=lambda nom: scores[nom]["accuracy"]
    )

    print("\nMeilleur modèle :", meilleur_modele)

    return (meilleur_modele,)

@app.cell
def _(meilleur_modele, modeles):

    print("Résumé du meilleur modèle :")

    modeles[meilleur_modele].summary()

    return


if __name__ == "__main__":
    app.run()
