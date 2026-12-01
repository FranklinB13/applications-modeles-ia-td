import marimo

__generated_with = "0.25.0"
app = marimo.App(
    width="medium",
    app_title="TD 5 - Mini-TP Git, Python et PyTorch",
    auto_download=["html"],
)


@app.cell(hide_code=True)
def _():
    import sys
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    import torch.nn as nn
    from sklearn.datasets import load_digits
    from sklearn.linear_model import LogisticRegression
    from torch.utils.data import DataLoader, TensorDataset

    sys.path.insert(0, str(Path(mo.notebook_dir()).parent / "outils"))
    import tests_tp5 as tests
    import tp_utils as tp

    plt.rcParams["figure.dpi"] = 90
    return DataLoader, LogisticRegression, Path, TensorDataset, load_digits, mo, nn, np, plt, tests, torch, tp


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # TD 5 — Mini-TP : Git, Python et PyTorch

    **Module Application au deep learning · ING3 IA · durée : 1h30 (début de matinée)**

    Deux parties. D'abord Git et GitHub à plusieurs, sur le dépôt de votre groupe de projet. Ensuite les blocs de
    PyTorch qui servent dans tous les TD : un modèle, une boucle d'entraînement, une évaluation, une sauvegarde.
    Le support du mini-cours est dans `cours/Jour5_Git_Python_PyTorch.pdf`.

    Ouvrez ce notebook dans votre dépôt personnel, comme les autres TD. L'étape 1 se fait dans un terminal et
    sur GitHub.

    **Rappel du fonctionnement du notebook**

    - Exécuter une cellule : bouton de lecture à sa droite, ou Ctrl + Entrée (Cmd + Entrée sur Mac).
    - Cellules **À compléter** : remplacez le `raise NotImplementedError` par votre code, puis lisez la cellule
      de tests juste en dessous. Une étape se débloque quand les tests de l'étape précédente sont réussis.
    - Cellules **Votre réponse** : double-cliquez sur le texte pour l'éditer.
    - Une variable ne peut être définie que dans **une seule cellule** : dans vos cellules de test, donnez à vos
      variables un nom qui commence par un tiret bas (`_x`, `_modele`).

    | Étape | Contenu | Durée indicative |
    |---|---|---|
    | 1 | Git et GitHub : le dépôt du groupe, à plusieurs | 45 min |
    | 2 | NumPy : les formes, et normaliser les données | 10 min |
    | 3 | PyTorch : modèle, boucle d'entraînement, évaluation, sauvegarde | 25 min |
    | 4 | Rendre le mini-TP par une pull request | 10 min |
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 1 — Git et GitHub : le dépôt du groupe

    ### 1.1 Git et GitHub

    Git est un logiciel installé sur votre ordinateur. Il garde l'historique des fichiers d'un dossier sous forme
    de commits : des versions enregistrées, chacune avec un auteur et un message. GitHub est un site qui héberge
    une copie du dépôt. Les membres du groupe passent par lui pour s'échanger leurs commits, et c'est sur GitHub
    que se gèrent les accès et les pull requests. Tant que vous n'avez pas fait `git push`, rien ne quitte votre
    ordinateur.

    Avant d'arriver sur GitHub, une modification passe par trois zones de votre ordinateur.
    """)
    return


@app.cell(hide_code=True)
def _(tp):
    tp.schema_zones_git()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    | Commande | Ce qu'elle fait |
    |---|---|
    | `git clone <adresse>` | copie un dépôt GitHub sur votre ordinateur (une seule fois) |
    | `git status` | affiche ce qui a changé et ce qui partira au prochain commit |
    | `git add <fichier ou dossier>` | ajoute des modifications à la zone de préparation |
    | `git commit -m "message"` | enregistre ce qui est préparé dans l'historique local |
    | `git push` | envoie vos nouveaux commits sur GitHub |
    | `git pull` | récupère les commits des autres depuis GitHub et les fusionne avec les vôtres |
    | `git log --oneline` | affiche l'historique, un commit par ligne |

    Travaillez avec les membres de votre groupe de projet, chacun sur son ordinateur. Un groupe pas encore formé
    fait cette étape avec ses voisins, puis retire les dossiers ajoutés (`git rm -r prenom_nom`). Les commandes se
    tapent dans un terminal (PowerShell sous Windows). À la fin de l'étape, le groupe a son dépôt, un dossier par membre avec
    son TD 1, et le début de son README.

    ### 1.2 Une fois par ordinateur (chacun)

    ```bash
    git config --global user.name "Prénom Nom"
    git config --global user.email "votre.adresse@cyu.fr"
    git config --global pull.rebase false
    ```

    Les deux premières lignes ont normalement été faites au TD 1. La troisième indique à `git pull` de faire une
    fusion (merge) quand votre dossier et GitHub ont chacun des commits que l'autre n'a pas. Sans ce réglage,
    `git pull` s'arrête avec le message « You have divergent branches and need to specify how to reconcile
    them ».

    ### 1.3 Le dépôt du groupe : le dépôt personnel d'un membre

    Pas de nouveau dépôt à créer : un membre, appelé A ici, prête son dépôt personnel, qui devient le dépôt du
    groupe. Il est déjà relié au dépôt du cours, il contient l'environnement (`pyproject.toml`, `uv.lock`,
    `outils/`), et l'enseignant y est déjà collaborateur.

    A ouvre son dépôt sur GitHub : Settings, Collaborators, Add people, et ajoute les autres membres. A n'a rien
    à cloner : il continue dans son dossier habituel.

    ### 1.4 Cloner le dépôt du groupe (les autres membres)

    Acceptez l'invitation reçue par courriel ou dans les notifications GitHub. Puis, dans le dossier qui contient
    votre dépôt personnel (par exemple `Documents`), clonez le dépôt de A sous le nom `projet-usine` :

    ```bash
    git clone https://github.com/<compte-de-A>/<depot-de-A> projet-usine
    cd projet-usine
    uv sync
    ```

    Vos deux dépôts sont maintenant côte à côte :

    ```
    Documents/
        applications-modeles-ia-td/     votre dépôt personnel, où vous continuez les TD
        projet-usine/                   le dépôt du groupe (celui de A)
    ```

    Le dépôt du groupe ne reçoit que les copies de vos TD. Depuis `projet-usine`, votre dépôt personnel est
    `../applications-modeles-ia-td` (`..` est le dossier parent, aussi sous PowerShell). Adaptez si votre dépôt
    personnel porte un autre nom.

    **Point de contrôle :** `git remote -v`, dans `projet-usine`, affiche `origin` suivi de l'adresse du dépôt de A.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 1.5 Chacun son dossier, et le premier refus

    Chacun crée dans le dépôt du groupe son dossier `prenom_nom/` (minuscules, sans accent) et y copie son TD 1
    et le fichier `.html` correspondant. Exemple pour Léa Martin, depuis `projet-usine` :

    ```bash
    mkdir lea_martin
    mkdir lea_martin/__marimo__
    cp ../applications-modeles-ia-td/tp1_vision.py lea_martin/
    cp ../applications-modeles-ia-td/__marimo__/tp1_vision.html lea_martin/__marimo__/
    git status
    ```

    A travaille déjà dans le dépôt du groupe : pour lui, pas de `../applications-modeles-ia-td/` devant les
    fichiers (par exemple `cp tp1_vision.py hugo_petit/`).

    `git status` affiche le dossier comme non suivi :

    ```
    Untracked files:
      (use "git add <file>..." to include in what will be committed)
    	lea_martin/
    ```

    On l'ajoute à la zone de préparation, on vérifie, puis on fait le commit :

    ```bash
    git add lea_martin
    git status
    git commit -m "TD 1 de Léa"
    ```

    Après `git add`, `git status` liste les fichiers du prochain commit :

    ```
    Changes to be committed:
      (use "git restore --staged <file>..." to unstage)
    	new file:   lea_martin/__marimo__/tp1_vision.html
    	new file:   lea_martin/tp1_vision.py
    ```

    Faites ensuite `git push`, tous en même temps. Le premier push passe, les suivants sont refusés :

    ```
     ! [rejected]        main -> main (fetch first)
    hint: Updates were rejected because the remote contains work that you do not
    hint: have locally. This is usually caused by another repository pushing to
    hint: the same ref. If you want to integrate the remote changes, use
    hint: 'git pull' before pushing again.
    ```

    GitHub contient un commit que vous n'avez pas encore. Accepter votre push ferait disparaître ce commit, donc
    GitHub refuse.
    """)
    return


@app.cell(hide_code=True)
def _(tp):
    tp.schema_push_refuse()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Il faut d'abord récupérer ce commit. Git fait alors la fusion, et le push passe :

    ```bash
    git pull --no-edit
    git push
    ```

    `--no-edit` garde le message de fusion proposé par Git. Sans cette option, Git ouvre un éditeur de texte dans
    le terminal. Si deux membres poussent de nouveau en même temps, le second est encore refusé et refait la même
    chose.

    **Point de contrôle :** la page GitHub du dépôt affiche un dossier par membre. Pour relancer un TD depuis ce
    dossier, il faut modifier sa ligne d'import (voir `projet/SUJET.md`).

    ### 1.6 Un conflit, et sa résolution

    Si deux membres modifient des fichiers différents, ou des lignes différentes d'un même fichier, Git fusionne
    seul. S'ils modifient la même ligne, Git ne sait pas quelle version garder : c'est un conflit.

    Le README du dépôt est encore celui du cours, et vous allez le remplacer. Deux membres, A et B, modifient sa
    première ligne :

    - A la remplace par `# Projet Usine 4.0 : groupe <numéro>` ;
    - B la remplace par `# Projet Usine 4.0 : <vos prénoms>`.

    Chacun enregistre le fichier et fait `git commit -am "Titre du README"` (l'option `-a` ajoute tous les
    fichiers suivis qui ont été modifiés). A pousse en premier. Le push de B est refusé, B fait
    `git pull --no-edit` et obtient :

    ```
    Auto-merging README.md
    CONFLICT (content): Merge conflict in README.md
    Automatic merge failed; fix conflicts and then commit the result.
    ```

    Le fichier contient maintenant les deux versions, séparées par des marqueurs :

    ```
    <<<<<<< HEAD
    # Projet Usine 4.0 : Léa et Hugo
    =======
    # Projet Usine 4.0 : groupe 7
    >>>>>>> 909a39e0aa2ac43e8ee2a580d66a7e8f27b1fe12
    ```

    Entre `<<<<<<< HEAD` et `=======` se trouve la version de B, entre `=======` et `>>>>>>>` celle de GitHub.
    B ouvre `README.md`, garde la ligne voulue (ou combine les deux), supprime les trois lignes de marqueurs et
    enregistre. Puis :

    ```bash
    git add README.md
    git commit --no-edit
    git push
    ```

    Les autres membres récupèrent le résultat avec `git pull --no-edit`.

    **Point de contrôle :** `git log --oneline --graph` montre les deux commits « Titre du README » qui se
    rejoignent dans un commit de fusion. Recommencez en échangeant les rôles jusqu'à ce que chaque membre ait
    résolu un conflit.

    ### 1.7 Voir et annuler une modification

    `git diff` affiche les modifications pas encore committées, ligne par ligne. Ajoutez par exemple `, groupe 7`
    à la fin de la ligne « Module ING3 option IA, CY Tech » du README, puis tapez `git diff` :

    ```
    -Module ING3 option IA, CY Tech
    +Module ING3 option IA, CY Tech, groupe 7
    ```

    La ligne qui commence par `-` est l'ancienne version, celle qui commence par `+` la nouvelle. Pour annuler une
    modification pas encore committée et revenir à la version du dernier commit :

    ```bash
    git restore README.md
    ```

    La modification est perdue définitivement, puisqu'elle n'était dans aucun commit.

    ### 1.8 Ce qu'on ne versionne pas

    Le fichier `.gitignore`, à la racine du dépôt, liste ce que Git ignore. Celui du cours contient entre autres
    `donnees/`, `cache/`, `sorties/`, `modeles/*` et `.venv/`. Pour le vérifier, créez un fichier dans
    `donnees/` puis tapez `git status` : le fichier n'apparaît pas.

    Question (réponse dans la cellule suivante) : pourquoi ne versionne-t-on ni les données, ni `.venv/`, ni en
    général les poids des modèles ? Comment un autre membre peut-il quand même les obtenir ? GitHub refuse les
    fichiers de plus de 100 Mo.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    **Votre réponse :**

    ...
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 2 — NumPy : les formes, et normaliser les données

    La suite se fait dans ce notebook. Les données sont celles de `digits`, livré avec scikit-learn : 1 797
    chiffres manuscrits, en images de 8 x 8 pixels à valeurs entre 0 et 16.

    ### À compléter — TODO 1 : quelle forme ?

    `images = load_digits().images` a la forme `(1797, 8, 8)`. Sans exécuter de code, donnez la forme de chaque
    résultat ci-dessous, sous forme de tuple, par exemple `(1797, 8)`.

    - a. `images[0]`
    - b. `images.reshape(len(images), -1)`
    - c. `images.mean(axis=0)`
    - d. `images.mean(axis=(1, 2))`
    - e. `images[:, None]`
    """)
    return


@app.cell
def _():
    def formes():
        """Vos réponses : un tuple par question."""
        # TODO 1
        return {"a": (8, 8), "b": (1797, 64), "c": (8, 8), "d": (1797,), "e": (1797, 1, 8, 8)}
    return (formes,)


@app.cell(hide_code=True)
def _(formes, mo, tests, tp):
    ok_todo1, _affichage = tp.verifier(tests.tests_formes(formes), mo)
    _affichage
    return (ok_todo1,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Les données (fourni)

    `load_digits().data` contient les mêmes images, aplaties en lignes de 64 valeurs (question b). 1 200 images
    servent à l'entraînement, les autres à la validation.
    """)
    return


@app.cell(hide_code=True)
def _(load_digits, mo, np, tp):
    _d = load_digits()
    _ordre = np.random.default_rng(0).permutation(len(_d.target))
    X_tr, y_tr = _d.data[_ordre[:1200]], _d.target[_ordre[:1200]]
    X_va, y_va = _d.data[_ordre[1200:]], _d.target[_ordre[1200:]]
    _fig = tp.grille([x.reshape(8, 8) for x in X_tr[:10]], [f"étiquette {c}" for c in y_tr[:10]],
                     n_col=10, taille=1.2, cmap="gray_r")
    mo.vstack([_fig, mo.md(f"`X_tr` : forme {X_tr.shape} · `X_va` : forme {X_va.shape} · "
                           f"pixels constants dans l'entraînement : **{int((X_tr.std(axis=0) == 0).sum())}** "
                           "(des pixels du bord, toujours à 0)")])
    return X_tr, X_va, y_tr, y_va


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### À compléter — TODO 2 : normaliser avec les statistiques de l'entraînement

    Calculez la moyenne et l'écart-type de chaque colonne (chaque pixel) sur `X_train` uniquement (`axis=0`),
    puis appliquez-les à `X`. Comme au TD 3 et dans le projet, aucune statistique n'est calculée sur les données
    d'évaluation. Un pixel constant dans l'entraînement a un écart-type nul : remplacez cet écart-type par 1
    pour éviter les `nan` (avec `np.where`).
    """)
    return


@app.cell
def _(np):
    def normaliser(X_train, X):
        """Centre et réduit chaque colonne de X avec la moyenne et l'écart-type de X_train."""
        # TODO 2
        moyenne = X_train.mean(axis=0)
        ecart = X_train.std(axis=0)
        ecart = np.where(ecart == 0, 1.0, ecart)
        return (X - moyenne) / ecart
    return (normaliser,)


@app.cell(hide_code=True)
def _(mo, normaliser, tests, tp):
    ok_todo2, _affichage = tp.verifier(tests.tests_normaliser(normaliser), mo)
    _affichage
    return (ok_todo2,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 3 — PyTorch : modèle, boucle d'entraînement, évaluation, sauvegarde

    ### À compléter — TODO 3 : le modèle

    Réseau à une couche cachée : 64 entrées, 32 neurones cachés, ReLU, 10 sorties (un score par chiffre). Pas de
    softmax en sortie, `nn.CrossEntropyLoss` s'en charge.
    """)
    return


@app.cell
def _(nn):
    class Classifieur(nn.Module):
        def __init__(self):
            super().__init__()
            # TODO 3 : définissez les couches
            self.reseau = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10))

        def forward(self, x):  # x : (n, 64)
            # TODO 3 : renvoyez les scores, de forme (n, 10)
            return self.reseau(x)
    return (Classifieur,)


@app.cell(hide_code=True)
def _(Classifieur, mo, tests, tp):
    ok_todo3, _affichage = tp.verifier(tests.tests_classifieur(Classifieur), mo)
    _affichage
    return (ok_todo3,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Les données pour PyTorch (fourni)

    `TensorDataset` associe chaque image à son étiquette. `DataLoader` fournit des lots de 64, mélangés à chaque
    époque pour l'entraînement. Les images sont converties en `float32`, comme les poids du modèle, et les
    étiquettes en entiers `long`, le type attendu par `nn.CrossEntropyLoss`.
    """)
    return


@app.cell
def _(DataLoader, TensorDataset, X_tr, X_va, mo, normaliser, ok_todo2, torch, tp, y_tr, y_va):
    tp.bloquer_si(not ok_todo2, mo, "Terminez le TODO 2 pour préparer les données.")
    _x_tr = torch.tensor(normaliser(X_tr, X_tr), dtype=torch.float32)
    _x_va = torch.tensor(normaliser(X_tr, X_va), dtype=torch.float32)
    chargeur = DataLoader(TensorDataset(_x_tr, torch.tensor(y_tr, dtype=torch.long)), batch_size=64, shuffle=True)
    chargeur_val = DataLoader(TensorDataset(_x_va, torch.tensor(y_va, dtype=torch.long)), batch_size=256)
    _xb, _yb = next(iter(chargeur))
    mo.md(f"Un lot : images {tuple(_xb.shape)} ({_xb.dtype}), étiquettes {tuple(_yb.shape)} ({_yb.dtype}) · "
          f"{len(chargeur)} lots par époque")
    return chargeur, chargeur_val


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### À compléter — TODO 4 : une époque d'entraînement

    Pour chaque lot : remise à zéro des gradients, calcul des scores et de la perte, rétropropagation, mise à
    jour des poids. La fonction commence par `modele.train()` et renvoie la perte moyenne de l'époque, en nombre
    Python (`perte.item()`).
    """)
    return


@app.cell
def _(np):
    def une_epoque(modele, chargeur, critere, optimiseur):
        """Parcourt une fois les données d'entraînement. Renvoie la moyenne des pertes des lots."""
        # TODO 4
        modele.train()
        pertes = []
        for xb, yb in chargeur:
            optimiseur.zero_grad()
            perte = critere(modele(xb), yb)
            perte.backward()
            optimiseur.step()
            pertes.append(perte.item())
        return float(np.mean(pertes))
    return (une_epoque,)


@app.cell(hide_code=True)
def _(mo, tests, tp, une_epoque):
    ok_todo4, _affichage = tp.verifier(tests.tests_une_epoque(une_epoque), mo)
    _affichage
    return (ok_todo4,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### À compléter — TODO 5 : évaluer

    Renvoyez le taux de bonnes réponses, entre 0 et 1. Pensez à `modele.eval()`, qui désactive le dropout, et à
    `with torch.no_grad():`, qui évite de stocker ce qui sert au calcul des gradients. La classe prédite est
    celle qui a le score le plus élevé : `scores.argmax(dim=1)`.
    """)
    return


@app.cell
def _(torch):
    def evaluer(modele, chargeur):
        """Taux de bonnes réponses du modèle sur les données du chargeur."""
        # TODO 5
        modele.eval()
        bons = 0
        with torch.no_grad():
            for xb, yb in chargeur:
                bons += (modele(xb).argmax(dim=1) == yb).sum().item()
        return bons / len(chargeur.dataset)
    return (evaluer,)


@app.cell(hide_code=True)
def _(evaluer, mo, tests, tp):
    ok_todo5, _affichage = tp.verifier(tests.tests_evaluer(evaluer), mo)
    _affichage
    return (ok_todo5,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Entraînement et référence (fourni)

    Cette cellule utilise vos trois fonctions : 30 époques avec Adam, avec le taux de bonnes réponses en
    validation après chaque époque. Elle entraîne aussi une régression logistique sur les mêmes données
    normalisées, comme référence sans deep learning. Le tout prend quelques secondes sur CPU.
    """)
    return


@app.cell
def _(Classifieur, LogisticRegression, X_tr, X_va, chargeur, chargeur_val, evaluer, mo, nn, normaliser, ok_todo3,
      ok_todo4, ok_todo5, plt, torch, tp, une_epoque, y_tr, y_va):
    tp.bloquer_si(not (ok_todo3 and ok_todo4 and ok_todo5), mo, "Terminez les TODO 3, 4 et 5 pour lancer l'entraînement.")
    torch.manual_seed(0)
    modele = Classifieur()
    _critere = nn.CrossEntropyLoss()
    _optimiseur = torch.optim.Adam(modele.parameters(), lr=1e-3)
    _pertes, _scores = [], []
    for _ in range(30):
        _pertes.append(une_epoque(modele, chargeur, _critere, _optimiseur))
        _scores.append(evaluer(modele, chargeur_val))
    score_final = _scores[-1]
    _reference = LogisticRegression(max_iter=2000).fit(normaliser(X_tr, X_tr), y_tr)
    _score_reference = _reference.score(normaliser(X_tr, X_va), y_va)
    _fig, (_a1, _a2) = plt.subplots(1, 2, figsize=(9, 3))
    _a1.plot(range(1, 31), _pertes)
    _a1.set_xlabel("époque")
    _a1.set_ylabel("perte d'entraînement")
    _a2.plot(range(1, 31), _scores, label="votre réseau")
    _a2.axhline(_score_reference, color="gray", linestyle="--", label="régression logistique")
    _a2.set_xlabel("époque")
    _a2.set_ylabel("bonnes réponses en validation")
    _a2.legend(loc="lower right")
    _fig.tight_layout()
    mo.vstack([_fig, mo.md(f"Validation après 30 époques : réseau {score_final:.1%}, "
                           f"régression logistique {_score_reference:.1%}.")])
    return modele, score_final


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Question : sur ces images de 8 x 8 pixels, le réseau fait-il mieux que la référence ? Que faudrait-il
    vérifier avant de conclure, sachant qu'il n'y a eu qu'un seul entraînement ?
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    **Votre réponse :**

    ...
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### À compléter — TODO 6 : sauvegarder et recharger

    On sauvegarde les poids (`modele.state_dict()`) avec `torch.save`, et non l'objet Python complet. Pour
    recharger, on crée un nouveau `Classifieur`, on lui charge les poids lus par `torch.load` avec
    `load_state_dict`, puis on le passe en mode évaluation.
    """)
    return


@app.cell
def _(Classifieur, torch):
    def sauver(modele, chemin):
        # TODO 6
        torch.save(modele.state_dict(), chemin)

    def recharger(chemin):
        # TODO 6
        modele = Classifieur()
        modele.load_state_dict(torch.load(chemin))
        modele.eval()
        return modele
    return recharger, sauver


@app.cell(hide_code=True)
def _(Classifieur, Path, mo, recharger, sauver, tests, tp):
    _dossier = Path(mo.notebook_dir()) / "sorties"
    _dossier.mkdir(exist_ok=True)
    ok_todo6, _affichage = tp.verifier(tests.tests_sauvegarde(sauver, recharger, Classifieur, _dossier), mo)
    _affichage
    return (ok_todo6,)


@app.cell
def _(Path, chargeur_val, evaluer, mo, modele, ok_todo6, recharger, sauver, score_final, tp):
    tp.bloquer_si(not ok_todo6, mo, "Terminez le TODO 6.")
    _chemin = Path(mo.notebook_dir()) / "sorties" / "mini_tp_classifieur.pt"
    sauver(modele, _chemin)
    _score = evaluer(recharger(_chemin), chargeur_val)
    mo.md(f"Modèle entraîné : {score_final:.1%} · modèle rechargé depuis `{_chemin.name}` : {_score:.1%}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Lire une erreur de forme

    On donne au `Classifieur` un lot de 32 images de forme `(32, 8, 8)`, prises dans `load_digits().images`, au
    lieu de vecteurs de 64 valeurs. PyTorch renvoie :

    ```
    RuntimeError: mat1 and mat2 shapes cannot be multiplied (256x8 and 64x32)
    ```

    1. D'où vient le 256, et le 8 ? Et le `64x32` ?
    2. Quelle ligne faut-il ajouter avant l'appel au modèle ? (voir la question b du TODO 1)
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    **Votre réponse :**

    1. ...
    2. ...
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Étape 4 — Rendre le mini-TP par une pull request

    Dans le terminal, dans le dépôt du groupe (`projet-usine`, ou son dossier habituel pour A). Cette fois, personne ne pousse directement sur `main`. Chacun
    travaille sur une branche, c'est-à-dire une ligne d'historique séparée, puis demande sur GitHub qu'un autre
    membre la relise et la fusionne dans `main`. Cette demande s'appelle une pull request. Elle n'existe pas dans
    Git : c'est une fonction de GitHub.
    """)
    return


@app.cell(hide_code=True)
def _(tp):
    tp.schema_branche()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Enregistrez d'abord ce notebook, pour que marimo mette à jour `__marimo__/tp5_git_python_pytorch.html`.
    Ensuite, en remplaçant `lea` et `lea_martin` par vos noms :

    ```bash
    git checkout main
    git pull --no-edit
    git checkout -b mini-tp-lea
    cp ../applications-modeles-ia-td/tp5_git_python_pytorch.py lea_martin/
    cp ../applications-modeles-ia-td/__marimo__/tp5_git_python_pytorch.html lea_martin/__marimo__/
    git add lea_martin
    git commit -m "Mini-TP du Jour 5 de Léa"
    git push -u origin mini-tp-lea
    ```

    A copie sans le chemin `../applications-modeles-ia-td/`, comme à l'étape 1.5. `git checkout -b` crée la
    branche et passe dessus, ce qui remplace `git branch` suivi de `git checkout`.
    `git push -u origin mini-tp-lea` envoie la branche sur GitHub sous le même nom.

    Sur GitHub :

    1. Sur la page du dépôt, cliquez sur **Compare & pull request** dans le bandeau, ajoutez une phrase de
       description, puis cliquez sur **Create pull request**.
    2. Un autre membre ouvre la pull request (onglet **Pull requests**), regarde l'onglet **Files changed**, et
       laisse un commentaire s'il voit un problème.
    3. S'il n'y a rien à corriger, il clique sur **Merge pull request**, puis **Confirm merge**.

    Enfin, chacun revient sur `main` et récupère les fusions :

    ```bash
    git checkout main
    git pull --no-edit
    ```

    **Point de contrôle :** l'onglet **Pull requests**, filtre **Closed**, affiche une pull request fusionnée par
    membre, et chaque dossier `prenom_nom/` contient le TD 1 et le mini-TP avec leurs `.html`.

    ### Pour aller plus loin (si vous avez terminé)

    - Ajoutez dans `README.md` la liste des membres du groupe, par une pull request.
    - Ajoutez `nn.Dropout(0.2)` après la ReLU du `Classifieur`. Le score en validation change-t-il ? Relancez
      avec deux autres graines pour savoir si l'écart dépasse la variation due à la graine.
    """)
    return


if __name__ == "__main__":
    app.run()
