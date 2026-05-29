
import sys

sys.dont_write_bytecode = True

import time

import numpy as np

from sklearn.linear_model import Lasso
from sklearn.linear_model import LassoCV

from MultiplierBootstrap import set_alpha_grid
from MultiplierBootstrap import random_init_alpha

from MultiplierBootstrap import bootstrap_update_alpha

def naive_vs_bootstrap(

    coef : np.ndarray,

    X : np.ndarray, y : np.ndarray

) -> dict:
    
    n_samples = X.shape[0]

    alpha = random_init_alpha(
        
        X = X, y = y, 
        
        epsilon = 1e-3

    )
    
    naive = Lasso(
        
        alpha = alpha, 
        
        max_iter = int(1e4), tol = 1e-3

    )

    naive_time = time.perf_counter()

    naive.fit(X = X, y = y)

    naive_time = time.perf_counter() - naive_time

    naive_error = X @ (naive.coef_ - coef)/n_samples

    naive_error = np.linalg.norm(naive_error)

    bootstrap = Lasso(
        
        alpha = alpha, 
        
        max_iter = int(1e4), tol = 1e-3,

        warm_start = True

    )

    bootstrap_time = time.perf_counter()

    bootstrap.fit(X = X, y = y)

    residuals = y - bootstrap.predict(X = X)

    alpha = bootstrap_update_alpha(
        
        X = X, residuals = residuals,

        gamma = 0.05, n_multipliers = 1000

    )

    bootstrap.set_params(alpha = alpha)

    bootstrap.fit(X = X, y = y)

    bootstrap_time = time.perf_counter() - bootstrap_time

    bootstrap_error = X @ (bootstrap.coef_ - coef)/n_samples

    bootstrap_error = np.linalg.norm(bootstrap_error)

    result = {

        'base_error' : naive_error, 'base_time' : naive_time,

        'alt_error' : bootstrap_error, 'alt_time' : bootstrap_time

    }

    return result

def cross_val_vs_bootstrap(

    coef : np.ndarray,

    X : np.ndarray, y : np.ndarray

) -> dict:
    
    n_samples = X.shape[0]

    alphas = set_alpha_grid(
        
        n_alphas = 100, 
        
        X = X, y = y,

        epsilon = 1e-3

    )
    
    cross_val = LassoCV(

        cv = 5, alphas = alphas,
                
        max_iter = int(1e4), tol = 1e-3,

        n_jobs = -1

    )

    cross_val_time = time.perf_counter()

    cross_val.fit(X = X, y = y)

    cross_val_time = time.perf_counter() - cross_val_time

    cross_val_error = X @ (cross_val.coef_ - coef)/n_samples

    cross_val_error = np.linalg.norm(cross_val_error)

    alpha = random_init_alpha(
        
        X = X, y = y, 
        
        epsilon = 1e-3

    )

    bootstrap = Lasso(
        
        alpha = alpha,

        max_iter = int(1e4), tol = 1e-3,

        warm_start = True

    )

    bootstrap_time = time.perf_counter()

    bootstrap.fit(X = X, y = y)

    residuals = y - bootstrap.predict(X = X)

    alpha = bootstrap_update_alpha(
        
        X = X, residuals = residuals,

        gamma = 0.05, n_multipliers = 1000

    )

    bootstrap.set_params(alpha = alpha)

    bootstrap.fit(X = X, y = y)

    bootstrap_time = time.perf_counter() - bootstrap_time

    bootstrap_error = X @ (bootstrap.coef_ - coef)/n_samples

    bootstrap_error = np.linalg.norm(bootstrap_error)

    result = {

        'base_error' : cross_val_error, 'base_time' : cross_val_time,

        'alt_error' : bootstrap_error, 'alt_time' : bootstrap_time

    }

    return result


def cross_val_add_bootstrap(

    coef : np.ndarray,

    X : np.ndarray, y : np.ndarray

) -> dict:
    
    n_samples = X.shape[0]

    alphas = set_alpha_grid(
        
        n_alphas = 100, 
        
        X = X, y = y,

        epsilon = 1e-3

    )
    
    cross_val = LassoCV(

        cv = 5, alphas = alphas,
                
        max_iter = int(1e4), tol = 1e-3,

        n_jobs = -1

    )

    cross_val_time = time.perf_counter()

    cross_val.fit(X = X, y = y)

    cross_val_time = time.perf_counter() - cross_val_time

    cross_val_error = X @ (cross_val.coef_ - coef)/n_samples

    cross_val_error = np.linalg.norm(cross_val_error)

    bootstrap = Lasso(
        
        alpha = cross_val.alpha_,

        max_iter = int(1e4), tol = 1e-3,

        warm_start = True

    )

    bootstrap_time = time.perf_counter()

    bootstrap.fit(X = X, y = y)

    residuals = y - bootstrap.predict(X = X)

    alpha = bootstrap_update_alpha(
        
        X = X, residuals = residuals,

        gamma = 0.05, n_multipliers = 1000

    )

    bootstrap.set_params(alpha = alpha)

    bootstrap.fit(X = X, y = y)

    bootstrap_time = time.perf_counter() - bootstrap_time

    bootstrap_time += cross_val_time

    bootstrap_error = X @ (bootstrap.coef_ - coef)/n_samples

    bootstrap_error = np.linalg.norm(bootstrap_error)

    result = {

        'base_error' : cross_val_error, 'base_time' : cross_val_time,

        'alt_error' : bootstrap_error, 'alt_time' : bootstrap_time

    }

    return result

def fast_cross_val_add_bootstrap(

    coef : np.ndarray,

    X : np.ndarray, y : np.ndarray

) -> dict:
    
    n_samples = X.shape[0]

    alphas = set_alpha_grid(
        
        n_alphas = 100, 
        
        X = X, y = y,

        epsilon = 1e-3

    )
    
    cross_val = LassoCV(

        cv = 5, alphas = alphas,
                
        max_iter = int(1e4), tol = 1e-3,

        n_jobs = -1

    )

    cross_val_time = time.perf_counter()

    cross_val.fit(X = X, y = y)

    cross_val_time = time.perf_counter() - cross_val_time

    cross_val_error = X @ (cross_val.coef_ - coef)/n_samples

    cross_val_error = np.linalg.norm(cross_val_error)

    alphas = set_alpha_grid(
        
        n_alphas = 10, 
        
        X = X, y = y,

        epsilon = 1e-3

    )

    crude_cross_val = LassoCV(
        
        cv = 2, alphas = alphas,
                
        max_iter = int(1e4), tol = 1e-3,

        n_jobs = -1

    )

    bootstrap = Lasso(

        max_iter = int(1e4), tol = 1e-3,

        warm_start = True

    )

    bootstrap_time = time.perf_counter()

    crude_cross_val.fit(X = X, y = y)

    residuals = y - crude_cross_val.predict(X = X)

    alpha = bootstrap_update_alpha(
        
        X = X, residuals = residuals,

        gamma = 0.05, n_multipliers = 1000

    )

    bootstrap.set_params(alpha = alpha)

    bootstrap.fit(X = X, y = y)

    bootstrap_time = time.perf_counter() - bootstrap_time

    bootstrap_error = X @ (bootstrap.coef_ - coef)/n_samples

    bootstrap_error = np.linalg.norm(bootstrap_error)

    result = {

        'base_error' : cross_val_error, 'base_time' : cross_val_time,

        'alt_error' : bootstrap_error, 'alt_time' : bootstrap_time

    }

    return result

def bootstrap_vs_iterative(

    coef : np.ndarray,

    X : np.ndarray, y : np.ndarray

) -> dict:
    
    n_samples = X.shape[0]

    alpha = random_init_alpha(
        
        X = X, y = y, 
        
        epsilon = 1e-3

    )

    bootstrap = Lasso(
        
        alpha = alpha, 
        
        max_iter = int(1e4), tol = 1e-3,

        warm_start = True

    )

    bootstrap_time = time.perf_counter()

    bootstrap.fit(X = X, y = y)

    residuals = y - bootstrap.predict(X = X)

    alpha = bootstrap_update_alpha(
        
        X = X, residuals = residuals,

        gamma = 0.05, n_multipliers = 1000

    )

    bootstrap.set_params(alpha = alpha)

    bootstrap.fit(X = X, y = y)

    bootstrap_time = time.perf_counter() - bootstrap_time

    bootstrap_error = X @ (bootstrap.coef_ - coef)/n_samples

    bootstrap_error = np.linalg.norm(bootstrap_error)

    alpha = random_init_alpha(
        
        X = X, y = y, 
        
        epsilon = 1e-3

    )

    iterative = Lasso(
        
        alpha = alpha, 
        
        max_iter = int(1e4), tol = 1e-3,

        warm_start = True

    )

    iterative_time = time.perf_counter()

    for i in range(10):

        iterative.fit(X = X, y = y)

        residuals = y - iterative.predict(X = X)

        alpha = bootstrap_update_alpha(
            
            X = X, residuals = residuals,

            gamma = 0.05, n_multipliers = 1000

        )

        iterative.set_params(alpha = alpha)

        iterative.fit(X = X, y = y)

    iterative_time = time.perf_counter() - iterative_time

    iterative_error = X @ (iterative.coef_ - coef)/n_samples

    iterative_error = np.linalg.norm(iterative_error)

    result = {

        'base_error' : bootstrap_error, 'base_time' : bootstrap_time,

        'alt_error' : iterative_error, 'alt_time' : iterative_time

    }

    return result

def cross_val_vs_iterative(

    coef : np.ndarray,

    X : np.ndarray, y : np.ndarray

) -> dict:
    
    n_samples = X.shape[0]

    alphas = set_alpha_grid(
        
        n_alphas = 100, 
        
        X = X, y = y,

        epsilon = 1e-3

    )
    
    cross_val = LassoCV(

        cv = 5, alphas = alphas,
                
        max_iter = int(1e4), tol = 1e-3,

        n_jobs = -1

    )

    cross_val_time = time.perf_counter()

    cross_val.fit(X = X, y = y)

    cross_val_time = time.perf_counter() - cross_val_time

    cross_val_error = X @ (cross_val.coef_ - coef)/n_samples

    cross_val_error = np.linalg.norm(cross_val_error)

    alpha = random_init_alpha(
        
        X = X, y = y, 
        
        epsilon = 1e-3

    )

    iterative = Lasso(
        
        alpha = alpha, 
        
        max_iter = int(1e4), tol = 1e-3,

        warm_start = True

    )

    iterative_time = time.perf_counter()

    for i in range(10):

        iterative.fit(X = X, y = y)

        residuals = y - iterative.predict(X = X)

        alpha = bootstrap_update_alpha(
            
            X = X, residuals = residuals,

            gamma = 0.05, n_multipliers = 1000

        )

        iterative.set_params(alpha = alpha)

        iterative.fit(X = X, y = y)

    iterative_time = time.perf_counter() - iterative_time

    iterative_error = X @ (iterative.coef_ - coef)/n_samples

    iterative_error = np.linalg.norm(iterative_error)

    result = {

        'base_error' : cross_val_error, 'base_time' : cross_val_time,

        'alt_error' : iterative_error, 'alt_time' : iterative_time

    }

    return result
