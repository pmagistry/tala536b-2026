import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import keras
    from keras import layers, ops

    return keras, layers, mo, ops


@app.cell
def _(keras, layers, ops):
    d_model, seq_len, d_mlp = 8, 10, 32

    x_in = keras.Input(shape=(seq_len, d_model))

    # Auto-attention mono-tête
    Q = layers.Dense(d_model, use_bias=False, name="Wq")(x_in)
    K = layers.Dense(d_model, use_bias=False, name="Wk")(x_in)
    V = layers.Dense(d_model, use_bias=False, name="Wv")(x_in)

    #scores = ops.matmul(Q, ops.transpose(K, axes=(0, 2, 1))) / ops.sqrt(ops.cast(d_model, "float32"))
    scores = layers.Dot(axes=(-1, -1))([Q, K])   # (batch, seq, seq)
    scores = layers.Rescaling(1.0 / d_model**0.5, name="scaling")(scores)

    weights = layers.Softmax(axis=-1, name="attention_weights")(scores)

    attn = ops.matmul(weights, V)
    #attn = layers.Dot(axes=(-1, -1), name="aggregation")([weights, V])


    # connexion résiduelle + LayerNorm
    attn = layers.Dense(d_model, use_bias=False, name="Wo")(attn)
    h = layers.Add()([x_in, attn])
    h = layers.LayerNormalization()(h)

    # MLP position par position, avec résiduelle + normalisation
    y = layers.Dense(d_mlp, activation="relu", name="mlp_hidden")(h)
    y = layers.Dense(d_model, name="ffn_out")(y)
    h = layers.Add()([h, y])
    out = layers.LayerNormalization()(h)

    model = keras.Model(x_in, out)
    return (model,)


@app.cell
def _(model):

    model.summary()


@app.cell
def _(keras, mo, model):
    keras.utils.plot_model(model, show_dtype=True, show_shapes=True, show_layer_names=True, show_layer_activations=True)
    mo.image("./model.png")


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
