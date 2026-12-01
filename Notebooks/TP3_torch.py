


import marimo

__generated_with = "0.25.0"
app = marimo.App(width="medium")



@app.cell
def imports():
    import marimo as mo
    import numpy as np
    import torch
    import utils_tp3_torch as u
   
    return mo, np, torch, u


#  Lecture du corpus 
@app.cell
def _(u):
    corpus, labels, encodeur = u.load_data("./corpus-classif.json")
    print("Nombre de documents :", len(corpus))
    print("Classes :", labels)
    print("Codes des classes :", encodeur)
    # Comme le TP3 Keras : chaque document a un texte et un label.
    return corpus, labels, encodeur


#  Decoupage (70 % / 15 % / 15 %).
@app.cell
def _(corpus, u):
    train, dev, test = u.stratified_split(corpus)
    print("Train :", len(train[0]))
    print("Validation :", len(dev[0]))
    print("Test :", len(test[0]))
   
    return train, dev, test



@app.cell
def _(train, u):
    tv = u.create_textvectorizer(None, vocab_size=3000, sequence_length=200)
    tv.adapt(train[0])  
    vocabulaire = tv.get_vocabulary()
    print("Taille du vocabulaire :", len(vocabulaire))
    print("Premiers mots :", vocabulaire[:15])
    
    return tv, vocabulaire



@app.cell
def _(train, dev, test, tv, encodeur, u):
    X_train, Y_train = u.encode(train, tv, encodeur)
    X_valid, Y_valid = u.encode(dev, tv, encodeur)
    X_test, Y_test = u.encode(test, tv, encodeur)
    print("X_train :", X_train.shape, X_train.dtype)  # (N, 200), int64.
    print("Y_train :", Y_train.shape, Y_train.dtype)  # (N,), int64.
    print("Premier texte encodé :", X_train[0])
    print("Première catégorie encodée :", Y_train[0])
   
    return X_train, Y_train, X_valid, Y_valid, X_test, Y_test



@app.cell
def _(vocabulaire, labels, u, torch):
    torch.manual_seed(42)
    model = u.create_model_func(
        nb_input=200,  # Longueur des séquences de mots.
        vocab=vocabulaire,
        emb_size=100,  # Dimension des vecteurs de mots.
        nb_classes=len(labels),  
        dropout=0.5,
        optim="adam",  # optimiseur 
    )
    print("Paramètres entraînables :", sum(p.numel() for p in model.parameters() if p.requires_grad))
    print(model)  
    return (model,)


#  APPRENTISSAGE 
@app.cell
def _(model, X_train, Y_train, X_valid, Y_valid, u):
    history = u.train_model(
        model,
        X_train, Y_train,
        X_valid, Y_valid,
        epochs=100,  #  arrêt anticipé 
        batch_size=32,
        lr=0.001, 
        optim="adam",
        start_from_epoch=0,  # Surveillance dès la première époque
        patience=10,  # on arrete après 10 époques sans amélioration de val_loss
        weight_decay=0.0001,
    )
    return (history,)



@app.cell
def _(history, u):
    u.plot_history(history)
    return



@app.cell
def _(model, X_test, Y_test, history, u):
    
    print("Évaluation finale sur le jeu de test :")
    test_loss, test_accuracy = u.evaluate_model(model, X_test, Y_test)
    return test_loss, test_accuracy



@app.cell
def matrice_de_confusion(model, X_test, Y_test, labels, history, u):
    u.plot_confusion(model, X_test, Y_test, labels)
    return


# Exemple 
@app.cell
def _(model, X_test, labels, history, u):
    proba = u.predict_model(model, X_test[:1])[0]
    classe_predite = int(proba.argmax())
    print("Probabilités :", proba)
    print("Classe prédite :", labels[classe_predite])
    return


if __name__ == "__main__":
    app.run()
