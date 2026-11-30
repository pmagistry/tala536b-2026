
## Environnement de travail.

- n'hésitez pas à avoir un fichier `.py` supplémentaire avec vos fonctions utilitaires pour décharger le notebook

## Classification en 6 langues

- Modifier le chargement des données Collnu UD
- Modifier la structure réseau en conséquence RNN
- Ettiquetage morpho-syntaxique 


## Réaliser une évaluation propre 

- diviser correctement le corpus pour avoir des scores valides
- bonus: faire une matrice de confusion


## Expliquer ci-dessous vos difficultés ou posez vos questions

 **Dimensions et vocabulaires (`ValueError` / `NameError`) :** Passage des paramètres de classification (`SEQ_LEN=150`, `tv`, `labels`) au corpus UD (`MAX_LEN=80`, `len(word2id)+2` et `len(tag2id)+1` pour inclure les indices `0` de padding et `1` d'inconnu).
 **Passage en mode transducteur :** Activation de `return_sequences=True` pour obtenir une sortie 3D `(N, 80, nb_classes)` et ajustement de la taille des unités en mode `Bidirectional` (`emb_size // 2`) afin de préserver les connexions résiduelles (`Add()`).
 **Temps d'exécution sur CPU :** Réduction du temps d'entraînement (de ~3 min à quelques secondes par époque) en remplaçant le `LSTM(200)` (`batch_size=32`, `mask_zero=True`) par un `Bidirectional(GRU)` avec `emb_size=64`, `batch_size=128` et `mask_zero=False`.
 **Visualisation et environnement Marimo :** Aplatissement des tenseurs 2D (`ravel()`) et filtrage du padding (`Y != 0`) dans `plot_confusion`, reconstruction du vocabulaire ordonné depuis `word2id` pour `plot_embeddings`, et exécution directe dans les cellules pour contourner le cache de rechargement des modules sous Marimo.

### Observations sur les résultats
* **Rôle du padding (`mask_zero`) :** Sans masque en classification, les zéros de fin diluent l'état final du RNN. En mode transducteur sans masque, il est indispensable de filtrer l'indice `0` lors de l'évaluation et de la matrice de confusion pour ne pas biaiser la précision.
* **Apport de `Bidirectional` :** Essentiel en étiquetage morphosyntaxique, car la catégorie d'un mot dépend autant du contexte gauche (déterminant, auxiliaire) que du contexte droit.
* **Performances et plongements :** Le modèle atteint **97,89 % d'accuracy** sur le test (`es_ancora-ud`). La matrice de confusion montre une diagonale très nette (rares confusions entre classes proches comme `ADJ`/`NOUN` ou `PRON`/`DET`), 
et la projection **UMAP** confirme que l'espace d'embedding regroupe spontanément les mots par catégorie grammaticale.







