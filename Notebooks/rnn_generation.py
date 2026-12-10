import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo


@app.cell
def _():
    import keras 
    import tensorflow as tf
    from pathlib import Path
    import numpy as np
    import regex
    import unicodedata as ud

    from keras_hub.metrics import Perplexity

    return Path, Perplexity, keras, regex, tf, ud


@app.cell
def _(Path, regex, ud):
    txt = Path("./brassens_all.txt").read_text()
    lines = list(set(txt.splitlines()))
    txt = regex.sub("\s+", " ",txt)
    vocab = sorted([c for c in set(txt.lower()) if ud.category(c).startswith("L") or c == " "])
    return lines, vocab


@app.cell
def _(vocab):
    vocab


@app.cell
def _(keras, vocab):
    tv = keras.layers.TextVectorization(
        split="character",
        ragged=True, 
        vocabulary=["[EOL]"] + sorted(list(vocab))
    )
    return (tv,)


@app.cell
def _(tv):
    tv.get_vocabulary()


@app.cell
def _(lines, tf, tv):

    EOL = tf.constant([2], dtype=tf.int64)
    _ds = (
        tf.data.Dataset.from_tensor_slices(lines)
            .map(tv)
            .map(lambda x:(x, tf.concat([x[1:],EOL],axis=0)),num_parallel_calls=18)
    )
    _ds.save("data")


@app.cell
def _(Perplexity, keras, tf):
    def build_model(tv: keras.layers.TextVectorization, emb_size=10, gru_size=64):
        inputs = keras.layers.Input(shape=(None,))
        embeddings = keras.layers.Embedding(input_dim=tv.vocabulary_size(),
                                            output_dim=emb_size,
                                            mask_zero=True,

                                            name='emb'
                                           )(inputs)
        embeddings = keras.layers.Normalization(name="n1")(embeddings)
        embeddings = keras.layers.Dropout(0.3)(embeddings)
        rnn, state = keras.layers.GRU(gru_size,
                                      return_state=True, 
                                      return_sequences=True,
                                      use_cudnn=False,
                                      name='rnn')(embeddings)
        rnn = keras.layers.Dropout(0.3)(rnn)
        merged = keras.layers.Normalization(name="n2")(rnn)
        classif = keras.layers.Dense(tv.vocabulary_size(), name='classif', activation="softmax")(merged)
        model = keras.Model(inputs=inputs, outputs=classif)
        loss = tf.losses.SparseCategoricalCrossentropy(from_logits=False)
        # weighted_metrics=[keras.metrics.SparseCategoricalAccuracy()]
        model.compile(optimizer='adam', loss=loss, metrics=[Perplexity(from_logits=False, mask_token_id=0)])
        return model

    return (build_model,)


@app.cell
def _(build_model, tv):
    m =  build_model(tv,300,128)
    return (m,)


@app.cell
def _(m):
    m.summary()


@app.cell
def _(keras, lines, m, tf):
    early_stopping = keras.callbacks.EarlyStopping(
        monitor="perplexity",
        min_delta=0,
        patience=5,
        verbose=1,
        mode="min",
        baseline=None,
        restore_best_weights=True,
        start_from_epoch=20,
    )

    ds = (
        tf.data.Dataset.load("./data")
            .cache()
            .shuffle(len(lines))
            .padded_batch(32)
            .prefetch(tf.data.AUTOTUNE)
    )

    m.fit(ds, epochs=100, callbacks=[early_stopping])


@app.cell
def _(m, tf, tv):
    from keras_hub.samplers import Sampler, RandomSampler, GreedySampler, TopPSampler, TopKSampler

    class Generator():
        def __init__(self, model, sampler: Sampler):
            self.emb = model.get_layer('emb')
            self.n1 = model.get_layer('n1')
            self.n2 = model.get_layer('n2')
            self.rnn = model.get_layer('rnn')
            self.classif = model.get_layer('classif')
            self.sampler = sampler
            self.log = []     

        def _predict_next(self, last_char, state):
            e = self.emb(last_char, training=False)
            e = self.n1(e, training=False)
            output, new_state = self.rnn(e, initial_state=state, training=False)
            merged = self.n2(output, training=False)
            probs = self.classif(output, training=False)
            self.log.append(probs)
            next_char = self.sampler.get_next_token(probs[-1,:,:])
            return tf.reshape(next_char, [1,1]), new_state

        def predict_seq(self, lettre):
            result = list(lettre)
            state = None
            char = tf.reshape(tv(lettre),[len(lettre),1])
            stop = False
            while not stop:
                next_char, state = self._predict_next(char, state)
                decoded_char = tv.get_vocabulary()[tf.squeeze(next_char).numpy()]
                if decoded_char == "[EOL]" or len(result) > 100:
                    stop = True
                else:
                    result.append(decoded_char)
                    char = next_char
            return "".join(result)



    # In[16]:


    gen = Generator(m, TopPSampler(0.8))


    # In[27]:


    for _ in range( 20):
        line = gen.predict_seq("l")
        print(line)


if __name__ == "__main__":
    app.run()
