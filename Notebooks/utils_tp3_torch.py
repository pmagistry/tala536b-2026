


import json
from copy import deepcopy
from collections import Counter

import numpy as np
import regex
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split



def lower_and_filter_names(txt: str) -> str:
    
    txt = regex.sub(r"\p{P}", " ", txt)  
    txt = " ".join(txt.lower().split())  # Minuscules et espaces 
    for name in ["figaro", "libération", "france-info", "bfmtv", "bfm"]:
        txt = txt.replace(name, "")  
    return txt


def load_data(corpus_file="./corpus-classif.json", target="catégorie"):
    
    with open(corpus_file, encoding="utf-8") as f:
        data = json.load(f)  

    
    corpus = [
        {"label": item[target], "text": lower_and_filter_names(item["texte"])}
        for item in data
        if len(item["texte"].strip().split()) > 20 and item[target] != ""
    ]
    classes = sorted({item["label"] for item in corpus})
    code_classes = {label: i for i, label in enumerate(classes)}
    return corpus, classes, code_classes



def stratified_split(corpus, seed=42):
    
    texts = [item["text"] for item in corpus]
    labels = [item["label"] for item in corpus]
    # 70 % pour entraîner 
    x_train, x_tmp, y_train, y_tmp = train_test_split(
        texts, labels, test_size=0.30, stratify=labels, random_state=seed
    )
    # Les 30 % restants sont divisés en deux : 15 % validation, 15 % test.
    x_dev, x_test, y_dev, y_test = train_test_split(
        x_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=seed
    )
    return (x_train, y_train), (x_dev, y_dev), (x_test, y_test)



class TextVectorizer:
    

    def __init__(self, max_tokens=5000, sequence_length=30):
        self.max_tokens = max_tokens
        self.sequence_length = sequence_length
        self.vocab = None 
        self.word_to_id = None

    def adapt(self, texts):
        
        
        counts = Counter(word for text in texts for word in text.split())
        words = sorted(counts, reverse=True)  
        words.sort(key=lambda w: counts[w], reverse=True)  
        words = words[: self.max_tokens - 2]  
        self.vocab = ["", "[UNK]"] + words
        self.word_to_id = {word: i for i, word in enumerate(self.vocab)}
        return self

    def get_vocabulary(self):
        
        if self.vocab is None:
            raise RuntimeError("Appeler adapt(textes) avant get_vocabulary().")
        return self.vocab

    def __call__(self, texts):
        
        if self.word_to_id is None:
            raise RuntimeError("Appeler adapt(textes) avant la vectorisation.")
        rows = []
        for text in texts:
            # 1) Transformation chaque mot en indice ( inconnu -> indice 1)
            ids = [self.word_to_id.get(word, 1) for word in text.split()]
            
            ids = (ids[: self.sequence_length]
                   + [0] * max(0, self.sequence_length - len(ids)))
            rows.append(ids)
        return np.asarray(rows, dtype=np.int64)  


def create_textvectorizer(corpus, vocab_size=5000, sequence_length=30):
    
    return TextVectorizer(vocab_size, sequence_length)


def encode(subcorpus, tv, encodeur):
   
    texts, labels = subcorpus
    X = tv(texts)  
    Y = np.asarray([encodeur[label] for label in labels], dtype=np.int64)
    return X, Y



class ResidualBlock(nn.Module):
    

    def __init__(self, emb_size=200, dropout=0.5):
        super().__init__()
        self.dense = nn.Linear(emb_size, emb_size, bias=False)
        self.relu = nn.ReLU()
       
        self.normalization = nn.Identity()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        transformed = self.relu(self.dense(x)) 
        x = x + transformed  
        x = self.normalization(x)
        return self.dropout(x)  


class ModeleTP3(nn.Module):
    

    def __init__(self, voc_size, emb_size=200, nb_classes=7, dropout=0.5):
        super().__init__()
        # Chaque identifiant de mot est associé à un vecteur de 200 valeurs.
      
        self.embedding = nn.Embedding(voc_size, emb_size, padding_idx=0)
        nn.init.uniform_(self.embedding.weight, -0.05, 0.05)
        with torch.no_grad():
            self.embedding.weight[0].zero_()
        self.pool_normalization = nn.Identity()
        
        self.first_block = ResidualBlock(emb_size, dropout)
        
        self.other_blocks = nn.ModuleList(
            [ResidualBlock(emb_size, dropout) for _ in range(1)]
        )
        
        self.output = nn.Linear(emb_size, nb_classes, bias=False)

    def forward(self, x):
       
        mask = x.ne(0).unsqueeze(-1)
        x = self.embedding(x)
        x = (x * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        x = self.pool_normalization(x)
        x = self.first_block(x)
        for block in self.other_blocks:
            x = block(x)
        return self.output(x)  


def create_model_func(nb_input, vocab, emb_size=200, nb_classes=7,
                      dropout=0.5, optim="adam"):

    if nb_input <= 0:
        raise ValueError("nb_input doit être strictement positif.")

    if optim.lower() not in {"adam", "sgd"}:
        raise ValueError("Optimiseur pris en charge : 'adam' ou 'sgd'.")

    return ModeleTP3(len(vocab), emb_size, nb_classes, dropout)


def _to_tensors(X, Y, device):
    
    x = torch.as_tensor(np.asarray(X), dtype=torch.long, device=device)
    y = torch.as_tensor(np.asarray(Y), dtype=torch.long, device=device)
    return x, y


def evaluate_model(model, X, Y, loss_fn=None, batch_size=128, verbose=True):
    
    if loss_fn is None:
        loss_fn = nn.CrossEntropyLoss()
    device = next(model.parameters()).device
    X, Y = _to_tensors(X, Y, device)
    model.eval()  
    total_loss = 0.0
    correct = 0
    with torch.no_grad(): 
        for start in range(0, len(X), batch_size):
            xb = X[start:start + batch_size]
            yb = Y[start:start + batch_size]
            logits = model(xb)
            total_loss += loss_fn(logits, yb).item() * len(xb)
            correct += (logits.argmax(dim=1) == yb).sum().item()
    result = total_loss / len(X), correct / len(X)
    if verbose:
        print(f"loss: {result[0]:.4f} - accuracy: {result[1]:.4f}")
    return result


def train_model(model, X_train, Y_train, X_valid, Y_valid, *, epochs=100,
                batch_size=32, lr=0.001, optim="adam", start_from_epoch=0,
                patience=10, device="cpu", weight_decay=0.0001):
    
    model = model.to(device)
    X_train, Y_train = _to_tensors(X_train, Y_train, device)
    X_valid, Y_valid = _to_tensors(X_valid, Y_valid, device)

    
    loss_fn = nn.CrossEntropyLoss()
   
    if optim.lower() == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optim.lower() == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError("optim doit valoir 'adam' ou 'sgd'.")

    history = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}
    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    epochs_without_improvement = 0
    n = len(X_train)

    for epoch in range(epochs):
        model.train() 
        perm = torch.randperm(n, device=device)  
        total_loss = 0.0
        correct = 0

        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            xb, yb = X_train[idx], Y_train[idx]

            optimizer.zero_grad()
            logits = model(xb)  
            loss = loss_fn(logits, yb)  
            loss.backward() 
            optimizer.step()  
            total_loss += loss.item() * len(xb)
            correct += (logits.argmax(dim=1) == yb).sum().item()

        train_loss = total_loss / n
        train_acc = correct / n
        val_loss, val_acc = evaluate_model(
            model, X_valid, Y_valid, loss_fn=loss_fn, verbose=False
        )
        history["loss"].append(train_loss)
        history["accuracy"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_acc)

        print(f"epoch {epoch + 1}/{epochs} - loss: {train_loss:.4f} "
              f"- accuracy: {train_acc:.4f} - val_loss: {val_loss:.4f} "
              f"- val_accuracy: {val_acc:.4f}")

        # Surveiller la perte de validation dès le début.
        if epoch >= start_from_epoch:
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = deepcopy(model.state_dict())
                best_epoch = epoch + 1
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"Arrêt anticipé après {epoch + 1} époques.")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"Meilleurs poids restaurés : époque {best_epoch}, val_loss={best_val_loss:.4f}")
    return history



def predict_model(model, X, batch_size=128):
    
    device = next(model.parameters()).device
    X = torch.as_tensor(np.asarray(X), dtype=torch.long, device=device)
    model.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            logits = model(X[start:start + batch_size])
            probabilities = torch.softmax(logits, dim=1)  
            predictions.append(probabilities.cpu().numpy())
    return np.concatenate(predictions, axis=0)


def plot_history(history):
    
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric in zip(axes, ["loss", "accuracy"]):
        ax.plot(range(1, len(history[metric])+1), history[metric], label="Train")
        ax.plot(range(1, len(history[metric])+1), history["val_"+metric], label="Dev")
        ax.set(xlabel="Époque", ylabel=metric, title=metric)
        ax.legend()
    fig.tight_layout()
    return fig


def plot_confusion(model, X_test, Y_test, labels):
    
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    probabilities = predict_model(model, X_test)
    y_pred = probabilities.argmax(axis=1)
    display = ConfusionMatrixDisplay.from_predictions(
        Y_test, y_pred, labels=range(len(labels)), display_labels=labels,
        xticks_rotation=45
    )
    plt.tight_layout()
    return display.figure_
