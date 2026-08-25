import numpy as np


def portfolio_stats(w, mu, cov):
    """Rendement espere et volatilite d'un portefeuille."""
    mu_p = w @ mu
    sigma_p = np.sqrt(w @ cov @ w)
    return mu_p, sigma_p


def min_variance_weights(cov):
    """Poids du portefeuille de variance minimale, contrainte somme = 1."""
    ones = np.ones(cov.shape[0])
    x = np.linalg.solve(cov, ones)
    return x / x.sum()

def efficient_weights(mu, cov, mu_target):
    """Poids de variance minimale pour un rendement cible."""
    ones = np.ones(cov.shape[0])
    inv_ones = np.linalg.solve(cov,ones)        # resoudre cov @ x = ones
    inv_mu = np.linalg.solve(cov, mu)          # resoudre cov @ x = mu
    A = ones @ inv_ones               # ones @ inv_ones
    B = ones @ inv_mu             # ones @ inv_mu
    C = mu @ inv_mu    # mu @ inv_mu
    D = A * C - B**2
    return ((C - B*mu_target) * inv_ones + (A*mu_target - B) * inv_mu) / D

