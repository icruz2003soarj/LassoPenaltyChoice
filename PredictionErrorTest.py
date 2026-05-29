
import json

from tqdm.contrib import itertools

import numpy as np

import matplotlib.pyplot as plt

import pandas as pd

def sparce_regression(

    residuals_sampler,

    n_samples : int, n_features : int,

    n_informative : int

) -> None:

    n_zeros = n_features - n_informative

    X = np.random.normal(

        loc = 0, scale = 1/np.sqrt(n_samples),

        size = (n_samples, n_features)

    )

    coef = np.random.normal(size = n_informative)

    coef = np.append(coef, np.zeros(shape = n_zeros))

    np.random.shuffle(coef)

    residuals  = residuals_sampler(size = n_samples)

    y = X @ coef + residuals

    return coef, X, y

def loading_results(

    arq_path : str,

    residuals_sampler, result_test,

    n_samples : int, 
    
    dimension_level : list, sparcity_level : list,

    n_tries : int

) -> None:

    results = {

        'sparcity' : [], 'dimension' : [],

        'base_error' : [], 'base_time' : [], 
        
        'alt_error' : [], 'alt_time' : []

    }

    loading = itertools.product(dimension_level, sparcity_level)

    for dimension, sparcity in loading:

        results['sparcity'].append(sparcity)

        results['dimension'].append(dimension)

        n_features = int(dimension*n_samples)

        n_informative = int(sparcity*n_features)

        base_error, alt_error = [], []

        base_time, alt_time = [], []

        for trie in range(n_tries):

            coef, X, y = sparce_regression(

                residuals_sampler = residuals_sampler,

                n_samples = n_samples, n_features = n_features, 

                n_informative = n_informative

            )

            result = result_test(coef = coef, X = X, y = y)

            base_error.append(result['base_error'])

            base_time.append(result['base_time'])

            alt_error.append(result['alt_error'])

            alt_time.append(result['alt_time'])

        results['base_error'].append(np.mean(base_error))

        results['base_time'].append(np.mean(base_time))

        results['alt_error'].append(np.mean(alt_error))

        results['alt_time'].append(np.mean(alt_time))

    with open(arq_path, 'w') as file:
        
        json.dump(results, file)

def view_result(
        
    arq_path : str,
        
    n_samples : int = None

) -> None:
    
    dataset = pd.read_json(arq_path)

    sparcity_level = np.sort(dataset['sparcity'].unique())

    nrows = len(sparcity_level)

    fig, axes = plt.subplots(

        nrows = nrows, ncols = 2,

        figsize = (15, 5*nrows), squeeze = False

    )

    for i, sparcity in enumerate(sparcity_level):

        subset = dataset.query(f'sparcity == {sparcity}')
        
        subset = subset.sort_values('dimension')

        axes[i, 0].plot(

            subset['dimension'], subset['base_error'],

            marker = 's', color = 'blue', label = 'Baseline'

        )

        axes[i, 0].plot(

            subset['dimension'], subset['alt_error'],

            marker = 's', color = 'red', label = 'Alternative'

        )

        if type(n_samples) == int: 

            theorical_bound = np.log(n_samples*subset['dimension'])

            theorical_bound = subset['dimension']*sparcity

            theorical_bound = np.sqrt(theorical_bound)

            axes[i, 0].plot(

                subset['dimension'], theorical_bound,

                linestyle = '--', color = 'black', label = 'Bound'

            )

        axes[i, 0].set_title(f'Sparsity = {sparcity:.4f}')

        axes[i, 0].set_xlabel('Dimensionality')

        axes[i, 0].set_ylabel('Prediction Error')

        axes[i, 0].legend()

        axes[i, 0].spines['top'].set_visible(False)

        axes[i, 0].spines['right'].set_visible(False)

        axes[i, 1].plot(

            subset['dimension'], subset['base_time'],

            marker = 's', color = 'blue', label = 'Baseline'

        )

        axes[i, 1].plot(

            subset['dimension'], subset['alt_time'],

            marker = 's', color = 'red', label = 'Alternative'

        )

        axes[i, 1].set_title(f'Sparsity = {sparcity:.4f}')

        axes[i, 1].set_xlabel('Dimensionality')

        axes[i, 1].set_ylabel('Seconds')

        axes[i, 1].legend()

        axes[i, 1].spines['top'].set_visible(False)

        axes[i, 1].spines['right'].set_visible(False)

    plt.tight_layout()

    plt.show()
