import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import utils_tp3 as u
    import torch
    import numpy as np

    return mo, torch, u


@app.cell
def _(history, plt, u):
    u.plot_history(history)
    plt.show()
    return


@app.cell
def _(X_test, Y_test, model):
    model.evaluate(X_test, Y_test, batch_size=1)
    return


@app.cell
def _(u):
    corpus, labels, encodeur = u.load_data()

    print("Nombre de textes :", len(corpus))
    print("Catégories :", labels)
    print("Encodage des catégories :", encodeur)
    return corpus, encodeur, labels


@app.cell
def _(corpus, u):
    train, dev, test = u.stratified_split(corpus)

    print("Entraînement :", len(train[0]))
    print("Validation :", len(dev[0]))
    print("Test :", len(test[0]))
    return dev, test, train


@app.cell
def _(corpus, u):
    tv = u.create_textvectorizer(corpus, 5000)

    print("Taille du vocabulaire :", len(tv.get_vocabulary()))
    print("Extrait du vocabulaire :", tv.get_vocabulary()[:20])
    return (tv,)


@app.cell
def _(dev, encodeur, test, train, tv, u):
    X_train, Y_train = u.encode(train, tv, encodeur)
    X_valid, Y_valid = u.encode(dev, tv, encodeur)
    X_test, Y_test = u.encode(test, tv, encodeur)

    print("X_train :", X_train.shape)
    print("Y_train :", Y_train.shape)
    print("X_valid :", X_valid.shape)
    print("Y_valid :", Y_valid.shape)
    print("X_test :", X_test.shape)
    print("Y_test :", Y_test.shape)
    return X_test, X_train, X_valid, Y_test, Y_train, Y_valid


@app.cell
def _(labels, tv, u):
    model = u.create_model_func(
        nb_input=30,
        vocab=tv.get_vocabulary(),
        emb_size=200,
        nb_classes=len(labels),
        dropout=0.5,
        optim="adam"
    )
    return (model,)


@app.cell
def _(X_train, X_valid, Y_train, Y_valid, model):
    history = model.fit(
        X_train,
        Y_train,
        epochs=10,
        batch_size=32,
        validation_data=(X_valid, Y_valid)
    )
    return (history,)


@app.cell
def _(history, u):
    u.plot_history(history)
    return


@app.cell
def _(X_test, Y_test, model):
    test_loss, test_accuracy = model.evaluate(
        X_test,
        Y_test,
        batch_size=1
    )

    print("Loss sur le test :", test_loss)
    print("Accuracy sur le test :", round(test_accuracy * 100, 2), "%")
    return


@app.cell
def _(X_test, Y_test, labels, model, u):
    u.plot_confusion(model, X_test, Y_test, labels)
    return


@app.cell
def _(model, tv, u):
    u.plot_embeddings(model, tv, layer_idx=1)
    return


@app.cell
def _(model):
    model.summary()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Analyse des résultats

    Après 10 époques d'entraînement, le modèle obtient :

    - Accuracy d'entraînement : 61,97 %
    - Accuracy de validation : 41,51 %
    - Accuracy de test : 47,66 %

    La matrice de confusion montre que les catégories sport
    et science sont les mieux reconnues. En revanche, aucun
    texte des catégories politique et économie n'est
    correctement classé.

    L'écart entre les performances d'entraînement et de
    validation suggère un possible début de surapprentissage.

    La petite taille du corpus et le déséquilibre entre les
    catégories pourraient également expliquer certaines erreurs.

    La visualisation UMAP permet de représenter les embeddings
    de 200 dimensions dans un espace à deux dimensions.
    Certains regroupements thématiques semblent apparaître,
    mais le chevauchement des mots rend leur interprétation
    difficile.

    Cette expérimentation de 10 époques constitue un premier
    test du modèle proposé dans le TP.
    """)
    return


@app.cell
def _():
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset

    return DataLoader, TensorDataset, nn, optim


@app.cell
def _(
    DataLoader,
    TensorDataset,
    X_test,
    X_train,
    X_valid,
    Y_test,
    Y_train,
    Y_valid,
    torch,
):
    train_dataset = TensorDataset(
        X_train.long(),
        torch.tensor(Y_train, dtype=torch.long)
    )

    valid_dataset = TensorDataset(
        X_valid.long(),
        torch.tensor(Y_valid, dtype=torch.long)
    )

    test_dataset = TensorDataset(
        X_test.long(),
        torch.tensor(Y_test, dtype=torch.long)
    )

    train_loader = DataLoader(
        train_dataset, batch_size=32, shuffle=True
    )

    valid_loader = DataLoader(
        valid_dataset, batch_size=32, shuffle=False
    )

    test_loader = DataLoader(
        test_dataset, batch_size=32, shuffle=False
    )

    print("Nombre de batchs train :", len(train_loader))
    print("Nombre de batchs validation :", len(valid_loader))
    print("Nombre de batchs test :", len(test_loader))
    return test_loader, train_loader, valid_loader


@app.cell
def _(nn, torch):
    class ClassifierTorch(nn.Module):

        def __init__(self, vocab_size, emb_size, nb_classes):
            super().__init__()

            self.embedding = nn.Embedding(vocab_size, emb_size)

            self.layers = nn.ModuleList([
                nn.Linear(emb_size, emb_size, bias=False)
                for _ in range(5)
            ])

            self.dropout = nn.Dropout(0.5)

            self.output = nn.Linear(
                emb_size, nb_classes, bias=False
            )

        def forward(self, x):
            x = self.embedding(x)
            x = x.mean(dim=1)

            for layer in self.layers:
                x = x + torch.relu(layer(x))
                x = self.dropout(x)

            return self.output(x)

    return (ClassifierTorch,)


@app.cell
def _(ClassifierTorch, labels, nn, optim, torch, tv):
    torch.manual_seed(42)

    torch_model = ClassifierTorch(
        vocab_size=len(tv.get_vocabulary()),
        emb_size=200,
        nb_classes=len(labels)
    )

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        torch_model.parameters(),
        lr=0.001
    )

    print(torch_model)

    print("Paramètres entraînables :",
          sum(p.numel() for p in torch_model.parameters()
              if p.requires_grad))
    return criterion, optimizer, torch_model


@app.cell
def _(criterion, optimizer, torch, torch_model, train_loader, valid_loader):
    torch_train_acc = []
    torch_valid_acc = []

    for epoch in range(10):

        torch_model.train()
        correct = 0
        total = 0

        for x_batch, y_batch in train_loader:

            optimizer.zero_grad()

            predictions = torch_model(x_batch)
            loss = criterion(predictions, y_batch)

            loss.backward()
            optimizer.step()

            correct += (predictions.argmax(dim=1) == y_batch).sum().item()
            total += y_batch.size(0)

        train_acc = correct / total
        torch_train_acc.append(train_acc)

        torch_model.eval()
        correct = 0
        total = 0

        with torch.no_grad():

            for x_batch, y_batch in valid_loader:

                predictions = torch_model(x_batch)

                correct += (predictions.argmax(dim=1) == y_batch).sum().item()
                total += y_batch.size(0)

        valid_acc = correct / total
        torch_valid_acc.append(valid_acc)

        print(
            f"Epoch {epoch + 1}/10 | "
            f"Train : {train_acc:.4f} | "
            f"Validation : {valid_acc:.4f}"
        )
    return torch_train_acc, torch_valid_acc


@app.cell
def _(torch_train_acc, torch_valid_acc):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 5))

    plt.plot(range(1, 11), torch_train_acc,
             label="Entraînement")

    plt.plot(range(1, 11), torch_valid_acc,
             label="Validation")

    plt.xlabel("Époques")
    plt.ylabel("Accuracy")
    plt.title("Courbes d'apprentissage - PyTorch")
    plt.legend()
    plt.grid()
    plt.show()
    return (plt,)


@app.cell
def _(test_loader, torch, torch_model):
    torch_model.eval()

    torch_test_correct = 0
    torch_test_total = 0

    with torch.no_grad():

        for _x, _y in test_loader:

            _pred = torch_model(_x).argmax(dim=1)

            torch_test_correct += (_pred == _y).sum().item()
            torch_test_total += _y.size(0)

    torch_test_accuracy = torch_test_correct / torch_test_total

    print("Accuracy PyTorch sur le test :",
          round(torch_test_accuracy * 100, 2), "%")

    print("Prédictions correctes :",
          torch_test_correct, "/", torch_test_total)
    return


@app.cell
def _(labels, plt, test_loader, torch, torch_model):
    from sklearn.metrics import ConfusionMatrixDisplay

    torch_predictions = []
    torch_true_labels = []

    torch_model.eval()

    with torch.no_grad():

        for _xb, _yb in test_loader:

            _outputs = torch_model(_xb)
            _preds = _outputs.argmax(dim=1)

            torch_predictions.extend(_preds.tolist())
            torch_true_labels.extend(_yb.tolist())

    ConfusionMatrixDisplay.from_predictions(
        torch_true_labels,
        torch_predictions,
        labels=list(range(len(labels))),
        display_labels=labels,
        xticks_rotation=45,
        cmap="Blues"
    )

    plt.title("Matrice de confusion - PyTorch")
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Comparaison des modèles Keras et PyTorch

    Les deux modèles utilisent les mêmes données, le même vocabulaire, une architecture similaire et un nombre identique de paramètres entraînables (1 201 400).

    Après 10 époques, le modèle Keras obtient une accuracy de 47,66 % sur les données de test, contre 26,17 % pour le modèle PyTorch.

    La matrice de confusion du modèle PyTorch montre une tendance à prédire la catégorie science. Aucun texte des catégories culture, politique et économie n'est correctement classé.

    La différence de performance pourrait notamment s'expliquer par les méthodes d'initialisation des poids, le déséquilibre des catégories et la durée limitée de l'entraînement.

    Cependant, des expérimentations supplémentaires seraient nécessaires pour vérifier ces hypothèses et déterminer les causes de cet écart.
    """)
    return


@app.cell
def _(nn):
    keras_initial_embedding = nn.Embedding(5000, 200)

    nn.init.uniform_(
        keras_initial_embedding.weight,
        a=-0.05,
        b=0.05
    )

    pytorch_initial_embedding = nn.Embedding(5000, 200)

    print("Initialisation de type Keras :")
    print("Écart-type :", keras_initial_embedding.weight.std().item())

    print("Initialisation par défaut de PyTorch :")
    print("Écart-type :", pytorch_initial_embedding.weight.std().item())
    return


@app.cell
def _(ClassifierTorch, labels, nn, optim, torch, tv):
    torch.manual_seed(42)

    torch_model_v2 = ClassifierTorch(
        vocab_size=len(tv.get_vocabulary()),
        emb_size=200,
        nb_classes=len(labels)
    )

    nn.init.uniform_(
        torch_model_v2.embedding.weight,
        a=-0.05,
        b=0.05
    )

    for _layer in torch_model_v2.layers:
        nn.init.xavier_uniform_(_layer.weight)

    nn.init.xavier_uniform_(torch_model_v2.output.weight)

    optimizer_v2 = optim.Adam(
        torch_model_v2.parameters(),
        lr=0.001
    )

    print("Écart-type des embeddings :",
          torch_model_v2.embedding.weight.std().item())
    return optimizer_v2, torch_model_v2


@app.cell
def _(
    criterion,
    optimizer_v2,
    torch,
    torch_model_v2,
    train_loader,
    valid_loader,
):
    torch_train_acc_v2 = []
    torch_valid_acc_v2 = []

    torch.manual_seed(42)

    for _epoch in range(10):

        torch_model_v2.train()
        _correct = 0
        _total = 0

        for _x, _y in train_loader:

            optimizer_v2.zero_grad()

            _pred = torch_model_v2(_x)
            _loss = criterion(_pred, _y)

            _loss.backward()
            optimizer_v2.step()

            _correct += (_pred.argmax(dim=1) == _y).sum().item()
            _total += _y.size(0)

        _train_acc = _correct / _total
        torch_train_acc_v2.append(_train_acc)

        torch_model_v2.eval()
        _correct = 0
        _total = 0

        with torch.no_grad():

            for _x, _y in valid_loader:

                _pred = torch_model_v2(_x)

                _correct += (_pred.argmax(dim=1) == _y).sum().item()
                _total += _y.size(0)

        _valid_acc = _correct / _total
        torch_valid_acc_v2.append(_valid_acc)

        print(
            f"Epoch {_epoch + 1}/10 | "
            f"Train : {_train_acc:.4f} | "
            f"Validation : {_valid_acc:.4f}"
        )
    return (torch_valid_acc_v2,)


@app.cell
def _(test_loader, torch, torch_model_v2):
    torch_model_v2.eval()

    torch_test_correct_v2 = 0
    torch_test_total_v2 = 0

    with torch.no_grad():

        for _x, _y in test_loader:

            _pred = torch_model_v2(_x).argmax(dim=1)

            torch_test_correct_v2 += (_pred == _y).sum().item()
            torch_test_total_v2 += _y.size(0)

    torch_test_accuracy_v2 = (
        torch_test_correct_v2 / torch_test_total_v2
    )

    print("Accuracy PyTorch V2 sur le test :",
          round(torch_test_accuracy_v2 * 100, 2), "%")

    print("Prédictions correctes :",
          torch_test_correct_v2, "/", torch_test_total_v2)
    return


@app.cell
def _(history, plt, torch_valid_acc, torch_valid_acc_v2):
    plt.figure(figsize=(9, 5))

    plt.plot(
        range(1, 11),
        history.history["val_accuracy"],
        label="Keras",
        marker="o"
    )

    plt.plot(
        range(1, 11),
        torch_valid_acc,
        label="PyTorch V1",
        marker="o"
    )

    plt.plot(
        range(1, 11),
        torch_valid_acc_v2,
        label="PyTorch V2",
        marker="o"
    )

    plt.xlabel("Époques")
    plt.ylabel("Accuracy de validation")
    plt.title("Comparaison des trois modèles")
    plt.legend()
    plt.grid()
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Influence de l'initialisation des poids

    La première reproduction du modèle en PyTorch a donné des performances inférieures à celles du modèle Keras, malgré une architecture similaire et un nombre identique de paramètres entraînables.

    Pour comprendre cette différence, nous avons étudié les méthodes d'initialisation des poids utilisées par les deux bibliothèques. Nous avons constaté une différence importante entre les écarts-types des embeddings initiaux.

    Nous avons donc réalisé une deuxième expérimentation en PyTorch avec une initialisation uniforme des embeddings et une initialisation Xavier uniforme des couches linéaires.

    Les résultats obtenus sur les données de test sont les suivants :

    - Keras : 47,66 %
    - PyTorch V1 : 26,17 %
    - PyTorch V2 : 57,94 %

    La modification de l'initialisation s'accompagne d'une amélioration de 31,77 points entre les deux versions de PyTorch.

    Cette expérimentation montre l'importance potentielle de l'initialisation des poids dans l'apprentissage des réseaux de neurones.

    Toutefois, plusieurs entraînements avec différentes graines aléatoires seraient nécessaires pour confirmer ces résultats. Les initialisations des embeddings et des couches linéaires ayant été modifiées simultanément, leurs effets respectifs ne peuvent pas être isolés.
    """)
    return


if __name__ == "__main__":
    app.run()
