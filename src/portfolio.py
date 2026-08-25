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

def tangency_weights(mu, cov, rf):
    """Poids du portefeuille de Sharpe maximal."""
    ones = np.ones(cov.shape[0])
    excess = mu - rf * ones         # mu - rf * vecteur de uns
    x = np.linalg.solve(cov, excess)               # resoudre cov @ x = excess
    return x / x.sum()          # normaliser


from scipy.optimize import minimize


def constrained_weights(mu, cov, mu_target, w_max=1.0):
    """Variance minimale sous contrainte de rendement, long only et poids plafonne."""
    n = cov.shape[0]

    def objective(w):
        return w @ cov @ w          # on minimise la variance, pas la vol

    constraints = [
        {"type": "eq", "fun": lambda w: w.sum() - 1},
        {"type": "eq", "fun": lambda w: w @ mu - mu_target},
    ]
    bounds = [(0.0, w_max)] * n
    w0 = np.ones(n) / n

    res = minimize(objective, w0, method="SLSQP",
                   bounds=bounds, constraints=constraints)
    if not res.success:
        raise ValueError(f"echec de l'optimisation : {res.message}")
    return res.x