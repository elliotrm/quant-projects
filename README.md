# Quant Projects

Implémentations from scratch de méthodes quantitatives de gestion de portefeuille.
Objectif : réimplémenter les formules plutôt que d'utiliser des librairies qui les cachent.

## Projet 1 : optimisation de portefeuille

### Génération de données (`src/simulate.py`)

Modèle à un facteur : $r_i = \alpha_i + \beta_i F + \varepsilon_i$

La covariance qui en découle, $\Sigma = \sigma_F^2 \beta\beta^\top + \mathrm{diag}(\sigma_\varepsilon^2)$,
est semi-définie positive par construction. Les rendements corrélés sont simulés
par décomposition de Cholesky.

### Optimisation (`src/portfolio.py`)

- `portfolio_stats` : rendement espéré $w^\top\mu$ et volatilité $\sqrt{w^\top\Sigma w}$
- `min_variance_weights` : solution fermée $\Sigma^{-1}\mathbf{1} / (\mathbf{1}^\top\Sigma^{-1}\mathbf{1})$
- `efficient_weights` : frontière efficiente par multiplicateurs de Lagrange

Les systèmes linéaires sont résolus par `np.linalg.solve` plutôt que par
inversion explicite, pour la stabilité numérique.

## Résultats

Sur un univers de 10 actifs, bêtas entre 0,6 et 1,4 :

| Portefeuille | Rendement | Volatilité |
|---|---|---|
| Équipondéré | 7,32 % | 18,39 % |
| Variance minimale | 6,26 % | 16,73 % |
| Cible 9 % | 9,00 % | 24,80 % |

La diversification fait passer la volatilité de 27,9 % en moyenne par titre à
18,4 % au niveau du portefeuille. Le risque de facteur, lui, est indiversifiable.

## Installation

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## À venir

- Portefeuille tangent et droite de marché des capitaux
- Contraintes réalistes (long only, poids maximum) via `scipy.optimize`
- Réplication d'indice sous contraintes ESG
- Pipeline factoriel et backtest
