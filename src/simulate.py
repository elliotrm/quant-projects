import numpy as np

def build_covariance(betas, sigma_factor, sigma_idio):
    # 1. le terme facteur : sigma_factor au carre, fois le produit exterieur des betas
    # 2. le terme idiosyncratique : matrice diagonale des sigma_idio au carre
    # 3. retourner la somme des deux
    facteur = sigma_factor**2 * np.outer(betas, betas)
    idiosyncratique = np.diag(sigma_idio**2)
    return (facteur + idiosyncratique)


def simulate_returns(mu, cov, n_periods, seed=None):
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(cov)
    Z = rng.standard_normal((n_periods, cov.shape[0]))
    return mu + Z @ L.T
