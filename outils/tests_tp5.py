"""Tests automatiques du TD 5 (mini-TP Python et PyTorch, graphes, apprentissage par renforcement)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


# ================================================================ TD 5a : GRAPHES
def _petit_graphe():
    # chemin 0 - 1 - 2, plus un nœud isolé 3
    A = torch.zeros(4, 4)
    A[0, 1] = A[1, 0] = A[1, 2] = A[2, 1] = 1
    return A


# ---------------------------------------------------------------- TD 5a, TODO 1
def tests_normalisation(normaliser_adjacence):
    def forme_et_symetrie():
        N = normaliser_adjacence(_petit_graphe())
        assert tuple(N.shape) == (4, 4), f"forme attendue (4, 4), obtenue {tuple(N.shape)}"
        assert torch.allclose(N, N.T, atol=1e-6), "la matrice normalisée doit rester symétrique"

    def boucles():
        N = normaliser_adjacence(_petit_graphe())
        assert (torch.diagonal(N) > 0).all(), "chaque nœud doit se voir lui-même : ajoutez l'identité (A + I) avant de normaliser"
        assert abs(N[3, 3].item() - 1) < 1e-6, "un nœud isolé n'a que lui-même comme voisin : son coefficient vaut 1"

    def valeurs():
        N = normaliser_adjacence(_petit_graphe())
        # degrés avec boucle : 2, 3, 2, 1
        assert abs(N[0, 0].item() - 1 / 2) < 1e-5, f"N[0, 0] = 1 / racine(2 x 2) = 0.5, obtenu {N[0, 0].item():.3f}"
        assert abs(N[0, 1].item() - 1 / np.sqrt(6)) < 1e-5, f"N[0, 1] = 1 / racine(2 x 3) = 0.408, obtenu {N[0, 1].item():.3f}"
        assert N[0, 2].item() == 0, "deux nœuds non reliés gardent un coefficient nul"

    def entree_intacte():
        A = _petit_graphe()
        copie = A.clone()
        normaliser_adjacence(A)
        assert torch.equal(A, copie), "la fonction ne doit pas modifier la matrice A reçue (travaillez sur une copie)"

    return [("forme et symétrie", forme_et_symetrie), ("boucles sur chaque nœud", boucles),
            ("valeurs sur un petit graphe", valeurs), ("l'entrée n'est pas modifiée", entree_intacte)]


# ---------------------------------------------------------------- TD 5a, TODO 2
def tests_couche_gcn(CoucheGCN):
    def forme():
        torch.manual_seed(0)
        c = CoucheGCN(5, 3)
        y = c(torch.randn(4, 5), torch.eye(4))
        assert tuple(y.shape) == (4, 3), f"forme attendue (4 nœuds, 3 dimensions), obtenue {tuple(y.shape)}"

    def identite():
        torch.manual_seed(0)
        c = CoucheGCN(5, 3)
        x = torch.randn(4, 5)
        assert torch.allclose(c(x, torch.eye(4)), c.lineaire(x), atol=1e-6), \
            "avec une adjacence identité (aucun voisin), la couche doit se réduire à la transformation linéaire"

    def agregation():
        torch.manual_seed(0)
        c = CoucheGCN(5, 3)
        x = torch.randn(4, 5)
        N = torch.full((4, 4), 0.25)  # chaque nœud fait la moyenne de tous
        y = c(x, N)
        assert torch.allclose(y, c.lineaire(x).mean(0, keepdim=True).expand(4, 3), atol=1e-5), \
            "la couche doit calculer A_norm @ (X W) : chaque nœud agrège les représentations de ses voisins"

    def voisinage():
        torch.manual_seed(0)
        c = CoucheGCN(2, 2)
        x = torch.randn(4, 2)
        N = torch.eye(4)
        N[0, 1] = 1.0
        x2 = x.clone()
        x2[1] += 5
        d = (c(x2, N) - c(x, N)).abs().sum(1)
        assert d[0] > 1e-4 and d[2] < 1e-6 and d[3] < 1e-6, "modifier le nœud 1 ne doit changer que lui-même et le nœud 0, qui l'a pour voisin"

    return [("forme de sortie", forme), ("sans voisin : simple couche linéaire", identite),
            ("agrégation des voisins", agregation), ("l'information ne passe que par les arêtes", voisinage)]


# ---------------------------------------------------------------- TD 5a, TODO 3
def tests_recommandation(recommander):
    emb = np.array([[1.0, 0.0], [0.9, 0.1], [0.8, 0.3], [0.0, 1.0], [-1.0, 0.0], [5.0, 0.2]])

    def ordre():
        r = [int(i) for i in recommander(emb, 0, k=3, deja_lies=[])]
        assert r == [5, 1, 2], f"les plus proches du nœud 0 (similarité cosinus) sont, dans l'ordre, [5, 1, 2]. Obtenu {r}"

    def exclusions():
        r = [int(i) for i in recommander(emb, 0, k=3, deja_lies=[1, 5])]
        assert 0 not in r, "on ne recommande pas un article à lui-même"
        assert 1 not in r and 5 not in r, "on ne recommande pas un article déjà cité (deja_lies)"
        assert r == [2, 3, 4], f"attendu [2, 3, 4], obtenu {r}"

    def nombre():
        assert len(recommander(emb, 3, k=2, deja_lies=[])) == 2, "la fonction doit renvoyer exactement k indices"

    return [("classement par similarité cosinus", ordre), ("exclut le nœud lui-même et ses voisins", exclusions), ("k résultats", nombre)]


# ================================================================ TD 5b : RENFORCEMENT
# ---------------------------------------------------------------- TD 5b, TODO 1
def tests_epsilon(choisir_action):
    def glouton():
        rng = np.random.default_rng(0)
        assert all(choisir_action(np.array([0.1, 0.9]), 0.0, rng) == 1 for _ in range(50)), \
            "avec epsilon = 0, on choisit toujours l'action de plus grande valeur"
        assert all(choisir_action(np.array([2.0, -1.0]), 0.0, rng) == 0 for _ in range(50)), "avec epsilon = 0 et Q = [2, -1], l'action 0"

    def aleatoire():
        rng = np.random.default_rng(0)
        a = [choisir_action(np.array([0.1, 0.9]), 1.0, rng) for _ in range(2000)]
        p = np.mean(a)
        assert 0.44 < p < 0.56, f"avec epsilon = 1, les deux actions sont tirées à parts égales : action 1 choisie {p:.0%} du temps"

    def intermediaire():
        rng = np.random.default_rng(0)
        a = [choisir_action(np.array([0.1, 0.9]), 0.2, rng) for _ in range(5000)]
        p = np.mean(a)
        assert 0.87 < p < 0.93, f"avec epsilon = 0.2, la meilleure action est choisie environ 90 % du temps (80 % + la moitié des 20 %), obtenu {p:.0%}"

    def type_retour():
        a = choisir_action(np.array([0.1, 0.9]), 0.0, np.random.default_rng(0))
        assert isinstance(a, (int, np.integer)), f"la fonction doit renvoyer un entier, obtenu {type(a).__name__}"

    return [("epsilon = 0 : toujours la meilleure action", glouton), ("epsilon = 1 : action au hasard", aleatoire),
            ("epsilon = 0.2 : mélange des deux", intermediaire), ("renvoie un entier", type_retour)]


# ---------------------------------------------------------------- TD 5b, TODO 2
def tests_q_learning(mise_a_jour_q):
    def cas_general():
        Q = np.zeros((3, 2))
        Q[1] = [2.0, 5.0]
        mise_a_jour_q(Q, 0, 1, recompense=1.0, etat_suivant=1, termine=False, alpha=0.5, gamma=0.9)
        assert np.isclose(Q[0, 1], 0.5 * (1 + 0.9 * 5)), f"Q[0, 1] = 0 + 0.5 x (1 + 0.9 x 5 - 0) = 2.75, obtenu {Q[0, 1]}"

    def etat_terminal():
        Q = np.zeros((3, 2))
        Q[1] = [2.0, 5.0]
        mise_a_jour_q(Q, 0, 0, recompense=1.0, etat_suivant=1, termine=True, alpha=0.5, gamma=0.9)
        assert np.isclose(Q[0, 0], 0.5), f"si l'épisode est terminé, il n'y a pas de futur : cible = récompense. Attendu 0.5, obtenu {Q[0, 0]}"

    def seule_la_case():
        Q = np.ones((3, 2))
        avant = Q.copy()
        mise_a_jour_q(Q, 2, 1, 1.0, 0, False, 0.1, 0.99)
        avant[2, 1] = Q[2, 1]
        assert np.array_equal(Q, avant), "seule la case Q[etat, action] doit être modifiée"

    def etats_tuples():
        Q = np.zeros((2, 2, 2))
        Q[1, 1] = [3.0, 1.0]
        mise_a_jour_q(Q, (0, 1), 1, 2.0, (1, 1), False, 1.0, 0.5)
        assert np.isclose(Q[0, 1, 1], 2 + 0.5 * 3), ("l'état peut être un tuple d'indices (c'est le cas pour CartPole) : "
                                                     "accédez à la case par Q[etat][action] et aux valeurs suivantes par Q[etat_suivant]")

    return [("formule de mise à jour", cas_general), ("état terminal", etat_terminal),
            ("une seule case modifiée", seule_la_case), ("états sous forme de tuple", etats_tuples)]


# ---------------------------------------------------------------- TD 5b, TODO 3
def tests_cibles(cibles_dqn):
    r = torch.tensor([1.0, 1.0, 0.0])
    q_suiv = torch.tensor([[2.0, 4.0], [3.0, 1.0], [5.0, 6.0]])
    fini = torch.tensor([0.0, 1.0, 0.0])

    def valeurs():
        c = cibles_dqn(r, q_suiv, fini, 0.9)
        attendu = torch.tensor([1 + 0.9 * 4, 1.0, 0.9 * 6])
        assert torch.allclose(c, attendu), f"cibles attendues {attendu.tolist()}, obtenues {[round(float(v), 3) for v in c]}"

    def forme():
        c = cibles_dqn(r, q_suiv, fini, 0.9)
        assert tuple(c.shape) == (3,), f"une cible par transition : forme attendue (3,), obtenue {tuple(c.shape)}"

    def terminal():
        c = cibles_dqn(r, q_suiv, torch.ones(3), 0.9)
        assert torch.allclose(c, r), "quand l'épisode est terminé, la cible est la récompense seule"

    def sans_gradient():
        q = q_suiv.clone().requires_grad_(True)
        c = cibles_dqn(r, q, fini, 0.9)
        assert not c.requires_grad, "la cible ne doit pas transporter de gradient : utilisez .detach() (ou torch.no_grad())"

    return [("valeurs sur un exemple", valeurs), ("une cible par transition", forme),
            ("transitions terminales", terminal), ("pas de gradient dans la cible", sans_gradient)]


# ================================================================ MINI-TP : PYTHON ET PYTORCH
# ---------------------------------------------------------------- Mini-TP, TODO 1
def tests_formes(formes):
    images = np.zeros((1797, 8, 8))
    attendus = {
        "a": (images[0].shape, "images[0] : on prend la première image, il reste ses deux axes (8, 8)"),
        "b": (images.reshape(len(images), -1).shape, "reshape(len(images), -1) : un vecteur de 8 x 8 = 64 valeurs par image"),
        "c": (images.mean(axis=0).shape, "mean(axis=0) : l'axe des images disparaît, il reste une image moyenne"),
        "d": (images.mean(axis=(1, 2)).shape, "mean(axis=(1, 2)) : les deux axes des pixels disparaissent, il reste une valeur par image"),
        "e": (images[:, None].shape, "images[:, None] : None insère un axe de taille 1 à cette place (le canal d'une image en niveaux de gris)"),
    }

    def lire():
        rep = formes()
        if isinstance(rep, (tuple, list)) and len(rep) == 5:
            rep = dict(zip("abcde", rep))       # cinq réponses dans l'ordre : acceptées aussi
        assert isinstance(rep, dict), \
            'renvoyez un dictionnaire, une forme par question : {"a": (...), "b": (...), "c": (...), "d": (...), "e": (...)}'
        return rep

    def une(cle):
        def test():
            donne = lire().get(cle)
            assert donne is not None, f"la réponse {cle}. manque dans le dictionnaire"
            assert isinstance(donne, (tuple, list)), \
                f"{donne!r} n'est pas un tuple : un tuple à un seul élément s'écrit avec une virgule, par exemple (5,)"
            assert tuple(donne) == attendus[cle][0], f"{tuple(donne)} n'est pas la bonne forme. Indice : {attendus[cle][1]}"
        return test

    return [(f"forme {c}.", une(c)) for c in "abcde"]


# ---------------------------------------------------------------- Mini-TP, TODO 2
def tests_normaliser(normaliser):
    X_train = np.array([[0., 1., 5.], [0., 3., 5.], [0., 5., 5.], [0., 7., 5.]])
    X = np.array([[0., 4., 5.], [2., 10., 1.]])

    def forme():
        Z = normaliser(X_train, X)
        assert np.shape(Z) == (2, 3), f"forme attendue (2, 3) : autant de lignes que X, obtenue {np.shape(Z)}"

    def statistiques_entrainement():
        Z = np.asarray(normaliser(X_train, X_train))
        assert abs(Z[:, 1].mean()) < 1e-6 and abs(Z[:, 1].std() - 1) < 1e-6, \
            "après normalisation, chaque colonne de l'entraînement doit avoir une moyenne 0 et un écart-type 1 (axis=0)"

    def pas_de_fuite():
        Z = np.asarray(normaliser(X_train, X))
        attendu = (10 - 4) / np.sqrt(5)
        assert abs(Z[1, 1] - attendu) < 1e-6, \
            ("moyenne et écart-type se calculent sur X_train seul, puis s'appliquent à X : "
             f"attendu {attendu:.3f} pour X[1, 1], obtenu {Z[1, 1]:.3f}")

    def colonne_constante():
        Z = np.asarray(normaliser(X_train, X))
        assert np.isfinite(Z).all(), ("une colonne constante dans l'entraînement a un écart-type nul : "
                                      "remplacez cet écart-type par 1 pour ne pas diviser par zéro")
        assert abs(Z[1, 0] - 2) < 1e-6 and abs(Z[1, 2] + 4) < 1e-6, \
            "pour une colonne constante, le résultat doit être X - moyenne (écart-type remplacé par 1)"

    def entree_intacte():
        copie = X.copy()
        normaliser(X_train, X)
        assert np.array_equal(X, copie), "la fonction ne doit pas modifier X"

    return [("forme", forme), ("moyenne 0 et écart-type 1 sur l'entraînement", statistiques_entrainement),
            ("statistiques de l'entraînement seulement", pas_de_fuite), ("colonne constante", colonne_constante),
            ("l'entrée n'est pas modifiée", entree_intacte)]


# ---------------------------------------------------------------- Mini-TP, TODO 3
def tests_classifieur(Classifieur):
    def forme():
        torch.manual_seed(0)
        y = Classifieur()(torch.randn(7, 64))
        assert tuple(y.shape) == (7, 10), f"forme attendue (7 images, 10 scores), obtenue {tuple(y.shape)}"

    def parametres():
        n = sum(p.numel() for p in Classifieur().parameters())
        assert n == 64 * 32 + 32 + 32 * 10 + 10, \
            f"64 -> 32 -> 10 donne 2410 paramètres (poids et biais), obtenu {n}"

    def non_lineaire():
        torch.manual_seed(0)
        m = Classifieur()
        a, b, z = torch.randn(5, 64) * 3, torch.randn(5, 64) * 3, torch.zeros(5, 64)
        with torch.no_grad():
            ecart = (m(a + b) - (m(a) + m(b) - m(z))).abs().max().item()
        assert ecart > 1e-3, "sans ReLU entre les deux couches, deux couches linéaires n'en font qu'une : ajoutez nn.ReLU()"

    return [("forme de la sortie", forme), ("nombre de paramètres", parametres), ("une non-linéarité", non_lineaire)]


def _petit_probleme():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(64, 2, generator=g)
    y = (x[:, 0] + x[:, 1] > 0).long()
    return torch.utils.data.TensorDataset(x, y)


# ---------------------------------------------------------------- Mini-TP, TODO 4
def tests_une_epoque(une_epoque):
    critere = nn.CrossEntropyLoss()

    def la_perte_baisse():
        torch.manual_seed(0)
        m = nn.Linear(2, 2)
        opt = torch.optim.SGD(m.parameters(), lr=0.5)
        chargeur = torch.utils.data.DataLoader(_petit_probleme(), batch_size=16)
        pertes = [une_epoque(m, chargeur, critere, opt) for _ in range(15)]
        assert isinstance(pertes[0], float), \
            f"la fonction doit renvoyer un nombre Python (pensez à .item()), obtenu {type(pertes[0]).__name__}"
        assert pertes[-1] < 0.5 * pertes[0], \
            f"la perte devrait baisser nettement en 15 époques : {pertes[0]:.3f} puis {pertes[-1]:.3f}"

    def perte_moyenne():
        torch.manual_seed(0)
        m = nn.Linear(2, 2)
        opt = torch.optim.SGD(m.parameters(), lr=0.0)   # lr nul : les poids ne bougent pas
        chargeur = torch.utils.data.DataLoader(_petit_probleme(), batch_size=16)
        with torch.no_grad():
            attendu = float(np.mean([critere(m(x), y).item() for x, y in chargeur]))
        obtenu = une_epoque(m, chargeur, critere, opt)
        assert abs(obtenu - attendu) < 1e-5, \
            f"la fonction doit renvoyer la moyenne des pertes des lots : attendu {attendu:.4f}, obtenu {obtenu:.4f}"

    def mode_entrainement():
        m = nn.Sequential(nn.Linear(2, 2), nn.Dropout(0.5))
        m.eval()
        une_epoque(m, torch.utils.data.DataLoader(_petit_probleme(), batch_size=16), critere,
                   torch.optim.SGD(m.parameters(), lr=0.1))
        assert m.training, "commencez par modele.train() : le modèle a pu être laissé en mode évaluation"

    def gradients_remis_a_zero():
        donnees = _petit_probleme()
        chargeur = torch.utils.data.DataLoader(donnees, batch_size=64)   # un seul lot par époque
        torch.manual_seed(0)
        m = nn.Linear(2, 2)
        reference = nn.Linear(2, 2)
        reference.load_state_dict(m.state_dict())
        opt, opt_ref = torch.optim.SGD(m.parameters(), lr=0.1), torch.optim.SGD(reference.parameters(), lr=0.1)
        for _ in range(3):
            une_epoque(m, chargeur, critere, opt)
            for x, y in chargeur:
                opt_ref.zero_grad()
                critere(reference(x), y).backward()
                opt_ref.step()
        assert torch.allclose(m.weight, reference.weight, atol=1e-6), \
            ("les poids ne correspondent pas à une descente de gradient correcte : appelez "
             "optimiseur.zero_grad() à chaque lot, sinon les gradients s'additionnent d'un lot à l'autre")

    return [("la perte baisse", la_perte_baisse), ("renvoie la perte moyenne", perte_moyenne),
            ("mode entraînement", mode_entrainement), ("gradients remis à zéro", gradients_remis_a_zero)]


# ---------------------------------------------------------------- Mini-TP, TODO 5
class _Espion(nn.Module):
    """Renvoie l'entrée telle quelle, en notant si le calcul du gradient était actif."""

    def __init__(self):
        super().__init__()
        self.abandon = nn.Dropout(0.5)
        self.gradient_actif = []

    def forward(self, x):
        self.gradient_actif.append(torch.is_grad_enabled())
        return self.abandon(x)


def tests_evaluer(evaluer):
    x = torch.tensor([[2., 0.], [0., 2.], [2., 0.], [0., 2.]])
    y = torch.tensor([0, 1, 1, 1])                   # le score le plus haut donne 0, 1, 0, 1 : 3 bons sur 4
    chargeur = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=3)

    def valeur():
        a = evaluer(_Espion(), chargeur)
        assert isinstance(a, float), f"la fonction doit renvoyer un nombre Python, obtenu {type(a).__name__}"
        assert abs(a - 0.75) < 1e-6, f"3 bonnes réponses sur 4 : attendu 0.75, obtenu {a}"

    def mode_evaluation():
        m = _Espion()
        m.train()
        resultats = {evaluer(m, chargeur) for _ in range(10)}
        assert not m.training and resultats == {0.75}, \
            "appelez modele.eval() : sinon le dropout reste actif et le score change d'un appel à l'autre"

    def sans_gradient():
        m = _Espion()
        evaluer(m, chargeur)
        assert m.gradient_actif and not any(m.gradient_actif), \
            "faites les prédictions dans un bloc with torch.no_grad() : inutile de garder de quoi calculer des gradients"

    return [("taux de bonnes réponses", valeur), ("mode évaluation", mode_evaluation), ("sans gradient", sans_gradient)]


# ---------------------------------------------------------------- Mini-TP, TODO 6
def tests_sauvegarde(sauver, recharger, Classifieur, dossier):
    def memes_predictions():
        torch.manual_seed(0)
        m = Classifieur()
        chemin = dossier / "essai_sauvegarde.pt"
        sauver(m, chemin)
        m2 = recharger(chemin)
        x = torch.randn(5, 64)
        with torch.no_grad():
            assert torch.allclose(m(x), m2(x), atol=1e-6), "le modèle rechargé ne donne pas les mêmes sorties"

    def state_dict():
        m = Classifieur()
        chemin = dossier / "essai_sauvegarde.pt"
        sauver(m, chemin)
        contenu = torch.load(chemin)
        assert isinstance(contenu, dict), \
            "sauvegardez modele.state_dict() (les poids seuls), pas le modèle entier"

    def mode_evaluation():
        m = Classifieur()
        chemin = dossier / "essai_sauvegarde.pt"
        sauver(m, chemin)
        assert not recharger(chemin).training, "un modèle rechargé pour prédire doit être en mode évaluation (.eval())"

    return [("mêmes prédictions après rechargement", memes_predictions), ("les poids seuls (state_dict)", state_dict),
            ("mode évaluation", mode_evaluation)]
