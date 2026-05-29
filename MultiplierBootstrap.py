
import numpy as np

def set_max_alpha(

    X : np.ndarray, y : np.ndarray

) -> float:

    n_samples = X.shape[0]

    max_alpha = (X.T @ y)/n_samples

    max_alpha = np.max(np.abs(max_alpha))

    return max_alpha

def set_alpha_grid(

    n_alphas : int,

    X : np.ndarray, y : np.ndarray,

    epsilon : float

) -> float:

    max_alpha = set_max_alpha(X = X, y = y)

    min_alpha = epsilon*max_alpha

    log_min_alpha = np.log10(min_alpha)

    log_max_alpha = np.log10(max_alpha)

    alpha_grid = np.logspace(

        start = log_min_alpha, stop = log_max_alpha,

        num = n_alphas

    )

    return alpha_grid

def random_init_alpha(

    X : np.ndarray, y : np.ndarray,

    epsilon : float

) -> float:

    max_alpha = set_max_alpha(X = X, y = y)

    min_alpha = epsilon*max_alpha

    log_min_alpha = np.log10(min_alpha)

    log_max_alpha = np.log10(max_alpha)

    alpha = np.random.uniform(

        low = log_min_alpha,

        high = log_max_alpha

    )

    alpha = 10**alpha

    return alpha

def bootstrap_update_alpha(

    X : np.ndarray, residuals : np.ndarray,

    gamma : float, n_multipliers : int

) -> float:

    n_samples = X.shape[0]

    multiplier = np.random.normal(size = (n_samples, n_multipliers))

    alpha = X.T @ (residuals[ : , None]*multiplier)/n_samples

    alpha = np.quantile(np.max(np.abs(alpha), axis = 0), 1 - gamma)

    return alpha
