import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import os
    os.environ["KERAS_BACKEND"] = "torch"

    import keras
    import numpy as np
    from pathlib import Path
    from collections import Counter
    from sklearn.model_selection import train_test_split

    return Counter, Path, keras, train_test_split


@app.cell
def _(Path):
    corpus_path = Path.home() / "Downloads" / "teochew-word.conllu"
    corpus = corpus_path.read_text(encoding="utf-8")
    print(corpus[:1000])
    return (corpus,)


@app.cell
def _(corpus):
    blocks = corpus.strip().split("\n\n")

    print(len(blocks))
    print(blocks[0])
    return (blocks,)


@app.cell
def _(blocks):
    lines = blocks[0].splitlines()
    print(lines)
    return (lines,)


@app.cell
def _(lines):
    token_lines = []

    for line in lines:
        if not line.startswith("#"):
            token_lines.append(line)

    print(token_lines)
    return (token_lines,)


@app.cell
def _(token_lines):
    columns = token_lines[0].split("\t")
    print(columns)
    return (columns,)


@app.cell
def _(columns):
    word = columns[1]
    pos = columns[3]

    print(word)
    print(pos)


@app.cell
def _(token_lines):
    words = []
    pos_tags = []

    for _line in token_lines:
        _columns = _line.split("\t")
        words.append(_columns[1])
        pos_tags.append(_columns[3])

    print(words)
    print(pos_tags)


@app.cell
def _(blocks):
    sentences = []
    tags = []

    for _block in blocks:
        _words = []
        _pos_tags = []

        for _line in _block.splitlines():
            if not _line.startswith("#"):
                _columns = _line.split("\t")

                if len(_columns) == 10 and _columns[0].isdigit():
                    _words.append(_columns[1])
                    _pos_tags.append(_columns[3])

        if _words:
            sentences.append(_words)
            tags.append(_pos_tags)

    print(len(sentences))
    print(len(tags))
    return sentences, tags


@app.cell
def _(sentences, tags, train_test_split):
    X_train, X_temp, Y_train, Y_temp = train_test_split(
        sentences,
        tags,
        test_size=0.30,
        random_state=42
    )
    print(len(X_train))
    print(len(X_temp))
    return X_temp, X_train, Y_temp, Y_train


@app.cell
def _(X_temp, Y_temp, train_test_split):
    X_valid, X_test, Y_valid, Y_test = train_test_split(
        X_temp,
        Y_temp,
        test_size=0.5,
        random_state=42
    )

    print(len(X_valid))
    print(len(X_test))
    return X_test, X_valid, Y_test, Y_valid


@app.cell
def _(Counter, X_train):
    word_counts = Counter()

    for _sentence in X_train:
        word_counts.update(_sentence)

    print(word_counts.most_common(10))
    return (word_counts,)


@app.cell
def _(word_counts):
    vocab = {"[PAD]": 0, "[UNK]": 1}

    for _word, _count in word_counts.most_common():
        vocab[_word] = len(vocab)

    print(list(vocab.items())[:10])
    print(len(vocab))
    return (vocab,)


@app.cell
def _(Y_train):
    tag_set = set()

    for _sentence_tags in Y_train:
        tag_set.update(_sentence_tags)

    print(sorted(tag_set))
    return (tag_set,)


@app.cell
def _(tag_set):
    tag_to_id = {"[PAD]": 0}

    for _tag in sorted(tag_set):
        if _tag != "_":
            tag_to_id[_tag] = len(tag_to_id)

    print(tag_to_id)
    return (tag_to_id,)


@app.cell
def _(X_train, vocab):
    encoded_sentence = []

    for _word in X_train[0]:
        encoded_sentence.append(vocab.get(_word, 1))

    print(X_train[0])
    print(encoded_sentence)


@app.cell
def _(Y_train, tag_to_id):
    encoded_tags = []

    for _tag in Y_train[0]:
        encoded_tags.append(tag_to_id.get(_tag, 0))

    print(Y_train[0])
    print(encoded_tags)


@app.cell
def _(vocab):
    def encode_sentences(data):
        encoded = []

        for sentence in data:
            ids = []

            for word in sentence:
                ids.append(vocab.get(word, 1))

            encoded.append(ids)

        return encoded

    return (encode_sentences,)


@app.cell
def _(X_test, X_train, X_valid, encode_sentences):
    X_train_ids = encode_sentences(X_train)
    X_valid_ids = encode_sentences(X_valid)
    X_test_ids = encode_sentences(X_test)

    print(X_train_ids[:3])
    return X_test_ids, X_train_ids, X_valid_ids


@app.cell
def _(Y_test, Y_train, Y_valid, tag_to_id):
    def encode_tags(data):
        encoded = []

        for sentence_tags in data:
            ids = []

            for tag in sentence_tags:
                ids.append(tag_to_id.get(tag, 0))

            encoded.append(ids)

        return encoded

    Y_train_ids = encode_tags(Y_train)
    Y_valid_ids = encode_tags(Y_valid)
    Y_test_ids = encode_tags(Y_test)

    print(Y_train_ids[:3])
    return Y_test_ids, Y_train_ids, Y_valid_ids


@app.cell
def _(X_train_ids):
    max_len = max(len(_sentence) for _sentence in X_train_ids)
    print(max_len)
    return (max_len,)


@app.cell
def _(X_train_ids, keras, padding_len):
    X_train_pad = keras.utils.pad_sequences(
        X_train_ids,
        maxlen=padding_len,
        padding="post",
        value=0
    )

    print(X_train_pad[:3])
    print(X_train_pad.shape)
    return (X_train_pad,)


@app.cell
def _(X_test_ids, X_valid_ids, max_len):
    max_valid_len = max(len(_sentence) for _sentence in X_valid_ids)
    max_test_len = max(len(_sentence) for _sentence in X_test_ids)

    print("Train :", max_len)
    print("Validation :", max_valid_len)
    print("Test :", max_test_len)
    return max_test_len, max_valid_len


@app.cell
def _(max_len, max_test_len, max_valid_len):
    padding_len = max(max_len, max_valid_len, max_test_len)
    print(padding_len)
    return (padding_len,)


@app.cell
def _(X_test_ids, X_train_pad, X_valid_ids, keras, padding_len):
    X_valid_pad = keras.utils.pad_sequences(
        X_valid_ids,
        maxlen=padding_len,
        padding="post",
        value=0
    )

    X_test_pad = keras.utils.pad_sequences(
        X_test_ids,
        maxlen=padding_len,
        padding="post",
        value=0
    )

    print(X_train_pad.shape)
    print(X_valid_pad.shape)
    print(X_test_pad.shape)
    return X_test_pad, X_valid_pad


@app.cell
def _(Y_test_ids, Y_train_ids, Y_valid_ids, keras, padding_len):
    Y_train_pad = keras.utils.pad_sequences(
        Y_train_ids,
        maxlen=padding_len,
        padding="post",
        value=0
    )

    Y_valid_pad = keras.utils.pad_sequences(
        Y_valid_ids,
        maxlen=padding_len,
        padding="post",
        value=0
    )

    Y_test_pad = keras.utils.pad_sequences(
        Y_test_ids,
        maxlen=padding_len,
        padding="post",
        value=0
    )

    print(Y_train_pad.shape)
    print(Y_valid_pad.shape)
    print(Y_test_pad.shape)
    return Y_test_pad, Y_train_pad, Y_valid_pad


@app.cell
def _(Y_test_pad, Y_train_pad, Y_valid_pad):
    train_mask = (Y_train_pad != 0).astype("float32")
    valid_mask = (Y_valid_pad != 0).astype("float32")
    test_mask = (Y_test_pad != 0).astype("float32")

    print(Y_train_pad[0])
    print(train_mask[0])
    return test_mask, train_mask, valid_mask


@app.cell
def _(keras, padding_len, tag_to_id, vocab):
    model_rnn = keras.Sequential([
        keras.layers.Input(shape=(padding_len,)),

        keras.layers.Embedding(
            input_dim=len(vocab),
            output_dim=32,
            mask_zero=True
        ),

        keras.layers.SimpleRNN(
            32,
            return_sequences=True
        ),

        keras.layers.Dense(
            len(tag_to_id),
            activation="softmax"
        )
    ])

    model_rnn.summary()
    return (model_rnn,)


@app.cell
def _(keras, model_rnn):
    model_rnn.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        weighted_metrics=["accuracy"]
    )


@app.cell
def _(
    X_train_pad,
    X_valid_pad,
    Y_train_pad,
    Y_valid_pad,
    model_rnn,
    train_mask,
    valid_mask,
):
    history_rnn = model_rnn.fit(
        X_train_pad,
        Y_train_pad,
        sample_weight=train_mask,
        validation_data=(X_valid_pad, Y_valid_pad, valid_mask),
        epochs=50,
        batch_size=4
    )
    return (history_rnn,)


@app.cell
def _(history_rnn):
    import matplotlib.pyplot as plt

    plt.plot(history_rnn.history["accuracy"], label="Train")
    plt.plot(history_rnn.history["val_accuracy"], label="Validation")

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("SimpleRNN - Accuracy")
    plt.legend()
    plt.grid()
    plt.show()
    return (plt,)


@app.cell
def _(history_rnn, plt):
    plt.figure()

    plt.plot(history_rnn.history["loss"], label="Train")
    plt.plot(history_rnn.history["val_loss"], label="Validation")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("SimpleRNN - Loss")
    plt.legend()
    plt.grid()
    plt.show()


@app.cell
def _(X_test_pad, Y_test_pad, model_rnn, test_mask):
    test_loss_rnn, test_acc_rnn = model_rnn.evaluate(
        X_test_pad,
        Y_test_pad,
        sample_weight=test_mask
    )

    print("Test loss :", test_loss_rnn)
    print("Test accuracy :", test_acc_rnn)


@app.cell
def _(keras, padding_len, tag_to_id, vocab):
    model_birnn = keras.Sequential([
        keras.layers.Input(shape=(padding_len,)),

        keras.layers.Embedding(
            input_dim=len(vocab),
            output_dim=32,
            mask_zero=True
        ),

        keras.layers.Bidirectional(
            keras.layers.SimpleRNN(
                32,
                return_sequences=True
            )
        ),

        keras.layers.Dense(
            len(tag_to_id),
            activation="softmax"
        )
    ])

    model_birnn.summary()
    return (model_birnn,)


@app.cell
def _(
    X_train_pad,
    X_valid_pad,
    Y_train_pad,
    Y_valid_pad,
    keras,
    model_birnn,
    train_mask,
    valid_mask,
):
    model_birnn.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        weighted_metrics=["accuracy"]
    )

    history_birnn = model_birnn.fit(
        X_train_pad,
        Y_train_pad,
        sample_weight=train_mask,
        validation_data=(X_valid_pad, Y_valid_pad, valid_mask),
        epochs=50,
        batch_size=4
    )
    return (history_birnn,)


@app.cell
def _(history_birnn, plt):
    plt.figure()

    plt.plot(history_birnn.history["accuracy"], label="Train")
    plt.plot(history_birnn.history["val_accuracy"], label="Validation")

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("BiRNN - Accuracy")
    plt.legend()
    plt.grid()
    plt.show()


@app.cell
def _(history_birnn, plt):
    plt.figure()

    plt.plot(history_birnn.history["loss"], label="Train")
    plt.plot(history_birnn.history["val_loss"], label="Validation")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("BiRNN - Loss")
    plt.legend()
    plt.grid()
    plt.show()


@app.cell
def _(X_test_pad, Y_test_pad, model_birnn, test_mask):
    test_loss_birnn, test_acc_birnn = model_birnn.evaluate(
        X_test_pad,
        Y_test_pad,
        sample_weight=test_mask
    )

    print("Test loss :", test_loss_birnn)
    print("Test accuracy :", test_acc_birnn)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Dans ce TP, j'ai entraîné deux modèles pour l'étiquetage morphosyntaxique du teochew (UPOS) : un RNN simple et un RNN bidirectionnel.Le RNN simple obtient une accuracy de 30,99 % sur l'ensemble de test, contre 39,44 % pour le RNN bidirectionnel. Les deux modèles présentent un problème de surapprentissage, probablement lié à la petite taille du corpus. Il serait intéressant d'utiliser davantage de données pour améliorer les performances et vérifier ces résultats.
    """)


@app.cell
def _():
    import marimo as mo

    return (mo,)


if __name__ == "__main__":
    app.run()
