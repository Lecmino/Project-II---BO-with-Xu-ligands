import pandas as pd
import numpy as np

from sklearn.model_selection import LeavePOut
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.linear_model import BayesianRidge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from tqdm.notebook import tqdm


def get_round_0(not_a_feature):
    round_0_columns = pd.read_csv('archive/round_0_pbe0_columns.csv')['features'].values

    round_0_columns = list(set(round_0_columns).difference(not_a_feature))
    round_0_columns=[col+'_bltz' for col in round_0_columns]

    ids = pd.read_csv('archive/round_0_pbe0_ids.csv')['id'].values
    results_id = pd.read_csv('archive/round_0_results_ids.csv')['id'].values



    for i in range(len(round_0_columns)):
        if round_0_columns[i] == 'B1_bltz':
            round_0_columns[i]='B1(Pd-P)_bltz'

        elif round_0_columns[i] == 'L_bltz':
            round_0_columns[i]='L(Pd-P)_bltz'
        
        elif round_0_columns[i] == 'B5_bltz':
            round_0_columns[i]='B5(Pd-P)_bltz'
        
        elif round_0_columns[i] == 'd_P_Pd_bltz':
            round_0_columns[i]='d(P_Pd)_bltz'

    round_0_columns = [c for c in round_0_columns if "bv_5_molecular" not in c]

    return round_0_columns, ids, results_id



def select_features_round0(estimator, X, y, tol=10**-3, n_features='auto'):
    """
    Forward step feature selection
    """
    loo = LeavePOut(1)

    fs = SequentialFeatureSelector(estimator, tol=tol, n_features_to_select=n_features, direction='forward', scoring='neg_mean_squared_error', cv=loo, n_jobs=-1)
    fs.fit(X, y)
    mask = fs.get_support()
    features = X.columns
    selected_features = features[mask]
    estimator.fit(X[selected_features], y)
    return estimator, selected_features, mask

def make_linear_model_round0(X, y, name):
    features = X.columns

    brr=BayesianRidge()
    sc=StandardScaler()
    estimator=make_pipeline(sc, brr)
    estimator.fit(X, y)

    return {'estimator':estimator, 'features':features, 'name':name, 'has_coef':True}

def auto_linear_models_round0(ligands, results, features_name, target_name, n_models, tol=1e-3, n_features='auto'):

    data = pd.merge(ligands, results, how='left', on='id')
    data = data[~data[target_name].isna()]

    y = data[target_name]

    X = data[features_name]

    X_red = X.copy()
    features = X_red.columns

    models = []
    for i in tqdm(range(n_models)):
        brr = BayesianRidge()
        sc=StandardScaler()
        estimator = make_pipeline(sc, brr)


        estimator, selected_features, mask = select_features_round0(estimator, X_red, y, tol=tol, n_features=n_features)
        models.append({'estimator':estimator, 'features': selected_features, 'name': f'model_{i}', 'has_coef':True})
        X_red = X_red.loc[:, ~mask]
        features = features[~mask]

    return models