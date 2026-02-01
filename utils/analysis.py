import pandas as pd
import numpy as np

import seaborn as sns

import umap
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.cluster import SpectralClustering

from tqdm.notebook import tqdm
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import BayesianRidge
from sklearn.model_selection import LeavePOut, cross_val_score
from sklearn.feature_selection import SequentialFeatureSelector, VarianceThreshold
import math


from copy import deepcopy
from sklearn.metrics import r2_score
import matplotlib
import operator

from scipy.stats import norm

#%%%%%%%%%%%%%%%%%% Colors %%%%%%%%%%%%%%%%%%

backgrounds = ['#F6F2EE', '#E5E5E9', '#A5A083', '#6E788D']
accents = ['#C5373D', '#006EAE', '#CA9B23', '#429130', '#0096A0',  '#916953', '#A54891', '#E96900', '#96A00A']
pastels = ['#E9A0A5', '#9BCAE9', '#F6DC87', '#A0CA78', '#96CED3', '#DCBCA0', '#D3A9CE', '#FBBC7D', '#DCDC64']
intermediates = ['#DC6464', '#5496CE', '#E9C54E', '#5EB342', '#48BCBC', '#BC9678', '#B778B3', '#F29742', '#C5C500']

letters = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h']

#%%%%%%%%%%%%%%%%%% Utils %%%%%%%%%%%%%%%%%%

def get_features_name(df, not_a_feature):
    return list(set(df.columns).difference(not_a_feature))


#%%%%%%%%%%%%%%%%%% Min,Max,Bltz %%%%%%%%%%%%%%%%%%
def boltzman_avg(group, features, energy):
    """
    group: group from a dataframe 
    features: name of the features
    energy: column containing the energy

    return: averaged features
    """
    R = 8.314 #J K-1 mol-1
    R = R*0.000239 #kcal K-1 mol-1
    T = 298.15 #K
    RT = R*T

    #relative energies
    minG = group[energy].min()
    dG = (group[energy] - minG)*627.503  #Ha to kcal/mol

    Q = np.sum(np.exp(-dG/RT), axis=0)
    W = np.exp(-dG/RT)

    avg_features = np.sum(group[features].multiply(W, axis=0)/Q, axis=0)
    avg_features['id'] = group['id'].iloc[0]
    avg_features['conformer'] = 'avg'

    avg_features = avg_features.drop('conformer')
    avg_features.index+='_bltz'
    avg_features = avg_features.drop('id_bltz')

    return avg_features

def get_min(group):
    """
    group: group from a dataframe

    return: minimum features from the group
    """
    min_ = group.min()
    min_.index += '_min'
    min_ = min_.drop('id_min')
    return min_

def get_max(group):
    """
    group: group from a dataframe

    return: maximum features from the group
    """
    max_ = group.max()
    max_.index += '_max'
    max_ = max_.drop('id_max')
    return max_

def get_min_max_bltz_ligands(ligands, features_name, energy_column):
    """
    ligands: dataframe containing features and an id column
    features_name: list of the features name
    energy_column: the name of the column to use as energy for boltzman average

    return: ligands_min, ligands_max, ligands_bltz, ligands_min_max_boltz: dataframe with corresponding features + concatenated
    """

    ligands_min = ligands.groupby(by='id', as_index=False)[['id']+features_name].apply(lambda x: get_min(x))
    ligands_max = ligands.groupby(by='id', as_index=False)[['id']+features_name].apply(lambda x: get_max(x))
    ligands_bltz = ligands.groupby(by='id', as_index=False)[['id']+features_name].apply(lambda x: boltzman_avg(x, features_name, energy=energy_column))



    features_name_min = [x+'_min' for x in features_name]
    features_name_max = [x+'_max' for x in features_name]
    features_name_min_max = features_name_min + features_name_max
    features_name_min_max_bltz = features_name_min_max + features_name


    ligands_min_max = pd.merge(ligands_min, ligands_max, on='id')
    ligands_min_max_boltz = pd.merge(ligands_bltz, ligands_min_max, on='id')


    return ligands_min, ligands_max, ligands_bltz, ligands_min_max_boltz

def remove_discrete(data, features_name, threshold=0.1):

    uni_ratios = data[features_name].nunique()/len(data)
    uni = uni_ratios[uni_ratios < threshold].index.tolist()
    selected_features = sorted(list(set(features_name).difference(set(uni))), reverse=True)

    return data.drop(columns=uni), selected_features, uni


def list_correlations(df, features_name, corr_threshold):
    features = df[features_name]
    corr = features.corr()
    corr_abs = corr.abs()

    for i in range(len(corr)):
        for j in range(i+1, len(corr)):
            if  corr_abs.iloc[i, j] > corr_threshold:
                print(corr.columns[i], '-', corr.columns[j], corr.iloc[i, j])

    return

def view_correlations(df, features_name, corr_threshold):
    features = df[features_name]
    corr = features.corr()

    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    corr_col = [column for column in upper.columns if any(upper[column] > corr_threshold)]

    plt.figure(figsize=(10, 8))
    sns.heatmap(corr.loc[corr_col, corr_col], annot=False, cmap='coolwarm', center=0)
    plt.show()

def drop_correlations(df, features_name, corr_threshold):
    features = df[features_name]
    corr = features.corr().abs()

    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))

    to_drop = [column for column in upper.columns if any(upper[column] > corr_threshold)]
    #features_out = [f for f in features if f not in to_drop]
    features_out = sorted(list(set(features_name).difference(set(to_drop))), reverse=True)
    df_dropped = df.drop(to_drop, axis=1)
    return df_dropped, features_out, to_drop


#%%%%%%%%%%%%%%%%%% Reults %%%%%%%%%%%%%%%%%%
def plot_results(results, scale=1, yyield=False):


    dG_idx = 1

    if yyield:
        fig, ax = plt.subplots(1, 3, figsize=(9*scale,4*scale), gridspec_kw={'width_ratios': [6,1,1]})
        dG_idx = 2
    else:
        fig, ax = plt.subplots(1, 2, figsize=(9*scale,4*scale), gridspec_kw={'width_ratios': [6,1]})




    width= 0.35
    x = np.arange(len(results['id']))

    bar2 = ax[0].bar(x+width/2, results['ee'], width, label='ee (%)', color=intermediates[0])
    bar1 = ax[0].bar(x-width/2, results['yield'], width, label='yield (%)', color=intermediates[1])
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(results['id'], rotation=90)
    ax[0].legend()

    ax[0].spines['top'].set_visible(False)
    ax[0].spines['right'].set_visible(False)

    ee_results = results.dropna()


    if yyield:

        ax[1].scatter(0, 100, color='black')

        ax[1].spines['top'].set_visible(False)
        ax[1].spines['right'].set_visible(False)
        ax[1].spines['bottom'].set_visible(False)
        ax[1].set_xticks([])

        k = sns.violinplot(results, y=results['yield'], color=intermediates[1], ax=ax[1])
        k.set(ylim=(0,103), ylabel=r"Yield (%)")
        ax[1].set_xlim(-0.5, 0.5)

    s = sns.violinplot(results, y=ee_results['ddG'], color=intermediates[0], ax=ax[dG_idx])
    ax[dG_idx].scatter(0, 3, color='black')
    s.set(ylim=(results['ddG'].min()-0.3,3.1), ylabel=r"$\Delta \Delta G^{\ddagger}$ (kcal/mol)")


    ax[dG_idx].spines['top'].set_visible(False)
    ax[dG_idx].spines['right'].set_visible(False)
    ax[dG_idx].spines['bottom'].set_visible(False)
    ax[dG_idx].set_xticks([])
    ax[dG_idx].set_xlim(-0.5, 0.5)

    plt.tight_layout()
    plt.show()



#%%%%%%%%%%%%%%%%%% COORD map %%%%%%%%%%%%%%%%%%

def coordination_results(features, results, scale=1, label=True):
    df = pd.merge(results, features, on='id', how='left')

    distances = ['d(P_Pd)_bltz', 'd(S_Pd)_bltz', 'd(N_Pd)_bltz', 'd(O_Pd)_bltz', 'd(Csub_Pd)_bltz']


    theta = radar_factory(len(distances))

    fig, axes = plt.subplots(2+df.shape[0]%2, df.shape[0]//2, figsize=(10*scale,5*scale), subplot_kw=dict(projection='radar'))
    axes=axes.flatten()
    fig.subplots_adjust(wspace=0.5, hspace=0.2, top=0.85, bottom=0.05)

    for i in range(len(axes)):
        if i<len(df):
            axes[i].set_rgrids([0.2, 0.4, 0.6, 0.8])
            coordination_map(axes[i], df.iloc[i], distances)

            ee = f'{results.iloc[i]["ee"]:.2g}'
            ee = ', '+ee+'% ee' if ee !='nan' else ''
            axes[i].text(0.5, -0.3, f'{results.iloc[i]["yield"]}%' + ee, horizontalalignment='center', transform=axes[i].transAxes, fontsize=8)

            if i == len(df)-1 and label:
                axes[i].legend(['Coordination threshold'], loc=(1, 0),
                              labelspacing=0.1, fontsize='small')
        else:
            axes[i].set_axis_off()

    fig.savefig('figures/coordination.png', dpi=600)



def coordination_map(ax, ligand, distances):

    labels = ['P', 'S', 'N', 'O', 'C']


    Pd_cov_r = 139/100 #A
    cov_radii = np.array([107, 105, 71, 66, 73])/100 #A
    
    dcov = Pd_cov_r+cov_radii
    dcoord = dcov*1.25

    md = max(ligand[distances]/dcoord)
    
    theta = radar_factory(len(dcoord))

    ax.set_title(ligand['id'], weight='bold', size='medium', position=(0.5, 1.1),
                     horizontalalignment='center', verticalalignment='center')


    ax.plot(theta, np.ones_like(theta), color=backgrounds[3], label='Coordination threshold')
    ax.xaxis.grid(color=backgrounds[3], linewidth=0.5)
    
    ax.set_ylim(0, 1.5)

    clipped_distances = np.clip(2-ligand[distances]/dcoord, 0, max(2-ligand[distances]/dcoord))

    ax.plot(theta, clipped_distances, color=intermediates[0])
    ax.fill(theta, clipped_distances, facecolor=intermediates[0], label='_nolegend_')
    ax.set_varlabels(labels)


#%%%%%%%%%%%%%%%%%% Radar chart %%%%%%%%%%%%%%%%%%
#https://matplotlib.org/stable/gallery/specialty_plots/radar_chart.html

from matplotlib.patches import RegularPolygon
from matplotlib.path import Path
from matplotlib.projections import register_projection
from matplotlib.projections.polar import PolarAxes
from matplotlib.spines import Spine
from matplotlib.transforms import Affine2D


def radar_factory(num_vars):
    """
    Create a radar chart with `num_vars` Axes.

    This function creates a RadarAxes projection and registers it.

    Parameters
    ----------
    num_vars : int
        Number of variables for radar chart.
    frame : {'circle', 'polygon'}
        Shape of frame surrounding Axes.

    """
    # calculate evenly-spaced axis angles
    theta = np.linspace(0, 2*np.pi, num_vars, endpoint=False)

    class RadarTransform(PolarAxes.PolarTransform):

        def transform_path_non_affine(self, path):
            # Paths with non-unit interpolation steps correspond to gridlines,
            # in which case we force interpolation (to defeat PolarTransform's
            # autoconversion to circular arcs).
            if path._interpolation_steps > 1:
                path = path.interpolated(num_vars)
            return Path(self.transform(path.vertices), path.codes)

    class RadarAxes(PolarAxes):

        name = 'radar'
        PolarTransform = RadarTransform

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # rotate plot such that the first axis is at the top
            self.set_theta_zero_location('N')

            self.set_yticklabels([])
            self.yaxis.set_visible(False)
            #self.xaxis.set_visible(False)

        def fill(self, *args, closed=True, **kwargs):
            """Override fill so that line is closed by default"""
            return super().fill(closed=closed, *args, **kwargs)

        def plot(self, *args, **kwargs):
            """Override plot so that line is closed by default"""
            lines = super().plot(*args, **kwargs)
            for line in lines:
                self._close_line(line)

        def _close_line(self, line):
            x, y = line.get_data()
            # FIXME: markers at x[0], y[0] get doubled-up
            if x[0] != x[-1]:
                x = np.append(x, x[0])
                y = np.append(y, y[0])
                line.set_data(x, y)

        def set_varlabels(self, labels):
            self.set_thetagrids(np.degrees(theta), labels)
            self.tick_params(axis='x', pad=-4)

        def _gen_axes_patch(self):
            # The Axes patch must be centered at (0.5, 0.5) and of radius 0.5
            # in axes coordinates.

            return RegularPolygon((0.5, 0.5), num_vars,
                                      radius=.5, edgecolor="k")


        def _gen_axes_spines(self):
            # spine_type must be 'left'/'right'/'top'/'bottom'/'circle'.
            spine = Spine(axes=self,
                            spine_type='circle',
                            path=Path.unit_regular_polygon(num_vars))
            # unit_regular_polygon gives a polygon of radius 1 centered at
            # (0, 0) but we want a polygon of radius 0.5 centered at (0.5,
            # 0.5) in axes coordinates.
            spine.set_transform(Affine2D().scale(.5).translate(.5, .5)
                                + self.transAxes)
            return {'polar': spine}

    register_projection(RadarAxes)
    return theta


#%%%%%%%%%%%%%%%%%% UMAP %%%%%%%%%%%%%%%%%%

def plot_ligands(xtb_ligands, xtb_features, pbe_ligands, results, color=True, scale=1, alpha=0.7, highlight=None, figname='umap.png'):

    np.random.seed(11)

    X = xtb_ligands[xtb_features]

    u = umap.UMAP(n_components=2, n_neighbors=4, random_state=11)
    sc = StandardScaler()

    X_red = u.fit_transform(sc.fit_transform(X))

    spc = SpectralClustering(n_clusters=20)
    labels = spc.fit_predict(X_red)

    pbe_indices = list(xtb_ligands[xtb_ligands['id'].isin(pbe_ligands['id'])].index)
    results_indices = list(xtb_ligands[xtb_ligands['id'].isin(results['id'])].index)

    fig, ax = plt.subplots(figsize=(7*scale,4*scale))

    label_colors = [pastels[i%len(pastels)] for i in labels]

    if not color:
        label_colors = [backgrounds[1] for i in labels]

    ax.scatter(X_red[:, 0], X_red[:, 1], color=label_colors, s=40, alpha=alpha)
    if len(pbe_indices)>0:
        ax.scatter(X_red[pbe_indices, 0], X_red[pbe_indices, 1], marker='^', color=accents[1], s=50, linewidth=2.5, label='PBE0')
    ax.scatter(X_red[results_indices, 0], X_red[results_indices, 1], marker='^', color='black', s=50, linewidth=2.5, label='Exp.')

    if highlight:
        highlight_indices = list(xtb_ligands[xtb_ligands['id'].isin(highlight)].index)
        ax.scatter(X_red[highlight_indices, 0], X_red[highlight_indices, 1], edgecolors=accents[0], s=200, facecolor='none', linewidth=1.5)
        for id in highlight:
            idx = xtb_ligands[xtb_ligands['id']==id].index
            ax.annotate(id, (X_red[idx, 0], X_red[idx, 1]), xytext=(0,10), textcoords="offset points")

    ax.legend()

    ax.set_xlabel('Umap X')
    ax.set_ylabel('Umap Y')

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    #ax.set_facecolor(backgrounds[1])
    plt.show()
    plt.tight_layout()

    clusters = pd.DataFrame(xtb_ligands['id'])
    clusters['umap_x'] = X_red[:, 0]
    clusters['umap_y'] = X_red[:, 1]
    clusters['cluster'] = labels
    clusters['color'] = label_colors

    fig.savefig('figures/'+figname, dpi=600, bbox_inches='tight')

    return clusters

#%%%%%%%%%%%%%%%%%% Linear models %%%%%%%%%%%%%%%%%%

def ee_to_ddg(ee, T):
    """
    ee: ee values (0-99.999)
    T: temperature (K)

    return: ddG in kcal/mol
    """
    ee = ee/100

    R = 8.314   #J/mol K

    return R*T*np.log((1+ee)/(1-ee))*0.000239006    #J to kcal/mol

def ddg_to_ee(ddg, T):
    R = 8.314 #J/mol K
    f = 0.000239006 #J to kcal
    C = np.exp(ddg/(f*R*T))

    return 100*(C-1)/(C+1)

def select_features(estimator, X, y, tol=10**-3, n_features='auto'):
    """
    Forward step feature selection
    """
    loo = LeavePOut(1)

    fs = SequentialFeatureSelector(deepcopy(estimator), tol=tol, n_features_to_select=n_features, direction='forward', scoring='neg_mean_squared_error', cv=loo, n_jobs=-1)
    fs.fit(X, y)
    mask = fs.get_support()
    features = X.columns
    selected_features = features[mask]
    estimator.fit(X[selected_features], y)
    scores = cross_val_score(estimator, X[selected_features], y, cv=LeavePOut(1), scoring='neg_mean_squared_error')

    return estimator, selected_features, scores


def make_linear_model(ligands, results, features_name, target_name, name):
    data = pd.merge(ligands, results, how='left', on='id')
    data = data[~data[target_name].isna()]

    X = data[features_name]
    y = data[target_name]

    features = X.columns

    brr=BayesianRidge()
    sc=StandardScaler()
    estimator=make_pipeline(sc, brr)
    estimator.fit(X, y)

    return {'estimator':estimator, 'features':features, 'name':name, 'has_coef':True}


def auto_monovariate_models(ligands, results, features_name, target_name, n_models):
    loo = LeavePOut(1)

    data = pd.merge(ligands, results, how='left', on='id')
    data = data[~data[target_name].isna()]

    y = data[target_name]

    X = data[features_name]


    models = []
    for i, feature in enumerate(X.columns):
        X_red = X[[feature]]

        brr = BayesianRidge(compute_score=True)
        sc=StandardScaler()
        estimator = make_pipeline(sc, brr)
        

        scores = cross_val_score(estimator, X_red, y, cv=loo, scoring='neg_mean_absolute_error')

        estimator.fit(X_red, y)
        models.append({'estimator':estimator, 'features':[feature], 'name':f'mono_{i}', 'has_coef':True, 'loo_mse':-scores.mean()})

    models.sort(key=operator.itemgetter('loo_mse'))
    return models[:n_models]


def auto_linear_models(ligands, results, features_name, target_name, n_models, tol=1e-3, n_features='auto'):

    monovariate_models = auto_monovariate_models(ligands, results, features_name, target_name, n_models=len(features_name))
    feature_LOO_MSE = pd.DataFrame([(model['features'][0], model['loo_mse']) for model in monovariate_models], columns=['Feature', 'LOO_MSE'])


    data = pd.merge(ligands, results, how='left', on='id')
    data = data[~data[target_name].isna()]

    y = data[target_name]

    X_red = data[features_name]

    models = []
    for i in tqdm(range(n_models)):
        brr = BayesianRidge(compute_score=True)
        sc=StandardScaler()
        estimator = make_pipeline(sc, brr)
        estimator, selected_features, scores = select_features(estimator, X_red, y, tol=tol, n_features=n_features)

        models.append({'estimator':estimator, 'features': selected_features, 'name': f'model_{i}', 'has_coef':True, 'loo_mse':-scores.mean()})

        fts_mse = feature_LOO_MSE.loc[feature_LOO_MSE['Feature'].isin(selected_features)]

        first_feature = fts_mse.iloc[fts_mse['LOO_MSE'].argmin()]['Feature']

        X_red = X_red.drop(columns=[first_feature])

    models.sort(key=lambda x: x['loo_mse'])
    return models

def LOO_estimations(estimator, X, y, return_std=False):
    lpo = LeavePOut(1)

    cv_y_pred = []
    cv_y_test = []
    cv_y_pred_std = []

    try:
        X = X.values
    except:
        pass

    for i, (train_index, test_index) in enumerate(lpo.split(X)):
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]

        estimator.fit(X_train, y_train)


        if return_std:
            y_pred, y_pred_std = estimator.predict(X_test, return_std=True)
            cv_y_pred_std.append(y_pred_std)

        else:
            y_pred = estimator.predict(X_test)


        cv_y_pred.append(y_pred)
        cv_y_test.append(y_test)

        

    cv_y_pred = np.array(cv_y_pred).flatten()
    cv_y_test = np.array(cv_y_test).flatten()

    if return_std:
        cv_y_pred_std = np.array(cv_y_pred_std).flatten()
        return cv_y_test, cv_y_pred, cv_y_pred_std
    
    return cv_y_test, cv_y_pred



def adj_r2(cv_y_test, cv_y_pred, p):    

    n = len(cv_y_pred)

    r2_loo = r2_score(cv_y_test, cv_y_pred)

    if n-p-1 == 0:
        return r2_loo, np.Inf
    
    if p > n:
        return r2_loo, np.nan
    
    return r2_loo, 1-(1-r2_loo)*(n-1)/(n-p-1)

def parity_plot(fig, ax, estimator_, X, y, coefs=True, name=None, error_bars=True, background_cv=False):
    estimator = deepcopy(estimator_)

    matplotlib.rcParams.update({'font.size': 9})


    feature_names = X.columns

    #estimator.fit(X, y)
    if error_bars:
        y_pred, y_std = estimator.predict(X, return_std=True)

    else:
        y_pred = estimator.predict(X)

    #print(y_pred, y)

    l = min(y)
    u = max(y)

    llim = min(min(y), min(y_pred))
    ulim = max(max(y), max(y_pred))

    pad = (ulim-llim)*0.1

    llim-=pad
    ulim+=pad

    ax.set_xlim(llim, ulim)
    ax.set_ylim(llim, ulim)
    
    ax.plot([llim, ulim], [llim, ulim], '--', color=backgrounds[3])

    if error_bars:
        cv_y_test, cv_y_pred, cv_y_std = LOO_estimations(estimator, X, y, return_std=True)
        if background_cv:
            ax.errorbar(cv_y_test, cv_y_pred, yerr=cv_y_std, fmt='o', color=pastels[1], capsize=0, zorder=0, alpha=0.5)
        ax.errorbar(y, y_pred, yerr=y_std, fmt='o', color=accents[1], capsize=3, zorder=1)

    else:
        cv_y_test, cv_y_pred = LOO_estimations(estimator, X, y, return_std=False)
        if background_cv:
            ax.scatter(cv_y_test, cv_y_pred, color=pastels[1], capsize=0)
        ax.scatter(y, y_pred, color=intermediates[1], capsize=3)
    
    #ax.scatter(y, y_pred,)
    ax.set_xlabel(r'Exp. $\Delta\Delta G^‡$ (kcal/mol)')
    ax.set_ylabel(r'Predicted $\Delta\Delta G^{\ddagger}$ (kcal/mol)')

    if name:
        ax.set_title(name, loc='right', fontsize=9)

    scores = cross_val_score(estimator, X, y, cv=LeavePOut(1), scoring='neg_mean_absolute_error')
    r2 = r2_score(y, y_pred)

    r2_loo, adj = adj_r2(cv_y_test, cv_y_pred, X.shape[1])


    sadj = r'$R^2_{LOO, adj}$' + f' = {adj:.2f}' if adj is not np.nan else ''
    sr2 = r'$R^2 (R^2_{LOO})$' + f' = {r2:.2f} ({r2_loo:.2f})'

    j = f'N ={len(y_pred)}'+ '\n' + r'$MAE_{LOO} =$'+f'{-scores.mean():.3f}±{scores.std():.3f}'+'\n'+ sr2 + '\n' + sadj
    ax.text(0.01,0.73-0.03*(len(feature_names)-1),j, fontsize=8, transform=ax.transAxes)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


    if coefs:
        coefs = estimator.steps[-1][-1].coef_
        intercept = estimator.steps[-1][-1].intercept_

        j = "\n"

        k = ''.join(f'{"-" if coef<0 else "+"} {abs(coef):.2f} $\it{{{letter}}}$ {j if i%3==0 else ""}' for i, (coef, letter) in enumerate(zip(coefs, letters)))
        s = r'$\Delta\Delta G^‡$ = '+f"{'-' if intercept<0 else ''}{abs(intercept):.2f}" +k

        label = ''.join(f'$\it{{{letter}}}$: {feature}\n' for letter, feature in zip(letters,feature_names))

        if len(coefs) == 1:
            ax.text(0.52,0, s, transform=ax.transAxes, fontsize=8)
        else:
            ax.text(0.55,0.15, s, transform=ax.transAxes, backgroundcolor='white', fontsize=8)

        for i, (letter, feature, color) in enumerate(zip(letters,feature_names, accents)):
            y_pos = 1.01 + (len(feature_names) - i - 1) * 0.07
            ax.text(0, y_pos, f'$\it{{{letter}}}$: {feature}', color=color, transform=ax.transAxes, verticalalignment='bottom')

        if len(coefs) > 1:
            ins = ax.inset_axes([0.6,0.03,0.35,0.1])
            ins.barh(np.arange(len(feature_names))[::-1], width=coefs, height=1, color=accents)
            ins.yaxis.set_visible(False)
            ins.xaxis.set_visible(False)
            ins.spines['left'].set_visible(False)
            ins.spines['top'].set_visible(False)
            ins.spines['right'].set_visible(False)


def plot_models(models, ligands, results, target_name, error_bars=False, background_cv=False, figname='parity.png'):

    data = pd.merge(ligands, results, how='left', on='id')
    data = data[~data[target_name].isna()].reset_index(drop=True)

    n_models = len(models)
    n_rows = math.ceil(n_models/3)

    fig, ax = plt.subplots(n_rows, 3, figsize=(10,3.2*n_rows))
    ax = ax.flatten()

    max_n_features = 0

    for i, model in enumerate(models):
        parity_plot(fig, ax[i], model['estimator'], data[model['features']], data[target_name], name=model['name'], coefs=model['has_coef'], error_bars=error_bars, background_cv=background_cv)
        
        if model['has_coef']:
            n_feat = len(model['features'])
            if n_feat > max_n_features:
                max_n_features = n_feat

    #fig.subplots_adjust(hspace=0.2 + max_n_features*0.13, wspace=0.3)
    plt.tight_layout()
    plt.show()

    fig.savefig('figures/'+figname, dpi=600, bbox_inches='tight')


#%%%%%%%%%%%%%%%%%% Predictions %%%%%%%%%%%%%%%%%%

def plot_bivariate_distribution(features, results, model, target='ddG', padding=0.5):
    fig, ax = plt.subplots(figsize=(5,4))

    df = pd.merge(features, results, how='left', on='id')
    measured = df[~df[target].isna()]
    
    features_name = model['features']

    X = df[features_name].values
    X_mes = measured[features_name].values


    span_x = X[:, 0].max() - X[:, 0].min()
    span_y = X[:, 1].max() - X[:, 1].min()

    minx, maxx = X[:, 0].min() - span_x * padding, X[:, 0].max() + span_x * padding
    miny, maxy = X[:, 1].min() - span_y * padding, X[:, 1].max() + span_y * padding

    x = np.linspace(minx, maxx, 50)
    y = np.linspace(miny, maxy, 50)

    xx, yy = np.meshgrid(x, y)

    grid = np.c_[xx.ravel(), yy.ravel()]

    grid = pd.DataFrame(grid, columns=features_name)

    zz = model['estimator'].predict(grid)
    zz = zz.reshape(xx.shape)

    cntr = ax.contourf(xx, yy, zz, levels=20, cmap='RdBu_r', alpha=0.3)
    fig.colorbar(cntr, ax=ax, label=r'Predicted $\Delta\Delta G^{\ddagger}$')

    ax.scatter(X[:, 0], X[:, 1], color=intermediates[1], alpha=0.7, label='PBE0')
    ax.scatter(X_mes[:, 0], X_mes[:, 1], marker='^', color='black', s=50, linewidth=2.5, label='Exp.')

    ax.set_xlabel(features_name[0])
    ax.set_ylabel(features_name[1])

    ax.legend()

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


def plot_distributions(features, results, model, target, scale=1):
    features_name = model['features']

    fig, axes = plt.subplots(1, len(features_name), figsize=(2*len(features_name)*scale,3*scale))

    if len(features_name) == 1:
        axes = [axes]

    data = pd.merge(features, results, on='id', how='left')
    measured = data[~data[target].isna()]
    not_measured = data[data[target].isna()]

    coefs = model['estimator'].steps[-1][-1].coef_ if model['has_coef'] else None

    fig.suptitle(model['name'], fontsize=10)

    for i, (feature, ax) in enumerate(zip(features_name, axes)):
        sns.violinplot(measured, x=0, y=measured[feature], color=intermediates[1], alpha=1, ax=ax)
        sns.violinplot(not_measured, x = 1, y=not_measured[feature], ax=ax, color=pastels[1])
        ax.set_xticks([0,1], ['T', 'NT'], rotation=0)

        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        if model['has_coef']:
            xmin, xmax = ax.get_xlim()
            ymin, ymax = ax.get_ylim()
            
            if coefs[i]<0:
                ax.imshow([[0], [1]], interpolation='bicubic', extent=[xmin, xmax, ymin, ymax], aspect='auto', cmap='RdBu_r', alpha=0.1, zorder=-1)
            else:
                ax.imshow([[1], [0]], interpolation='bicubic', extent=[xmin, xmax, ymin, ymax], aspect='auto', cmap='RdBu_r', alpha=0.1, zorder=-1)
    
    plt.tight_layout()

def ei(mu,si,b_mu):
    u = (mu - b_mu) / si
    pdf = norm.pdf(u)
    cdf = norm.cdf(u)
    
    res = si * (u * cdf + pdf)
    res[si == 0] = 0

    return res

def compute_ei_models(ligands, results, models, target):
    """
    dataset: contains all the features, target and add_to_filter
    models: dict with keys() = features, estimator and name
    target: str
    add_to_filter: additional columns to return within the filter

    return: df with ei, filter_target and filter_ei (i.e. associated column names)
    
    """
    results_dropped = results[~results[target].isna()]

    ranking = pd.merge(ligands, results_dropped, how='left', on='id')
    best_ligand = ranking.iloc[[ranking[target].argmax()]]

    for i, model in enumerate(models):

        X_red = ranking[model['features']]
        y, std = model['estimator'].predict(X_red, return_std=True)

        y_best = best_ligand[target].values
        #y_best = model['estimator'].predict(best_ligand[model['features']])

        ranking[f'{model["name"]}_pred'] = y
        ranking[f'{model["name"]}_std'] = std
        ranking[f'{model["name"]}_ei'] = ei(y, std, y_best)
        ranking[f'{model["name"]}_ei_rank'] = pd.Series(ranking[f'{model["name"]}_ei']).rank(ascending=False)
        ranking[f'{model["name"]}_std_rank'] = pd.Series(ranking[f'{model["name"]}_std']).rank(ascending=False)

    return ranking

def add_ee(df, ddg_columns, T=298):
    for col in ddg_columns:
        df[col+'_ee'] = df[col].apply(lambda ddg: ddg_to_ee(ddg, T))
    return df


def add_ee_std(df, ee_columns, ddg_std_columns, T=298):
    #from Taylor expansion: https://en.wikipedia.org/wiki/Propagation_of_uncertainty, 
    # with ee = tanh(-ddG/2RT) => dee/d(ddG) = 1/2RT *(1-ee^2) => std_ee = dee/d(ddG) * std_ddg

    R = 8.314*0.000239006 #kcal/mol K

    ee = df[ee_columns].values/100
    ddg_std = df[ddg_std_columns].values

    std_prop = ddg_std*(1-ee**2)/(2*R*T)

    ee_std_columns = [ee_column + '_std' for ee_column in ee_columns]

    df.loc[:, ee_std_columns] = std_prop*100
    return df

def plot_predictions(fig, ax, ranking, model, models, sort_by='ei_rank', errors_name=None, xlabel= 'auto', ylabel= r'$\Delta \Delta G^{\ddagger} pred.$ (kcal/mol)', n_best= 5, ascending=True, target='ddG', ylim=0.5):

    x = np.arange(n_best)
    width = 0.2
    multiplier = 0

    ax.axhline(y=ranking[target].max(), label='Current best', linestyle='dashed', color=backgrounds[3], zorder=0)


    model_name = model['name']
    predictions_name = [model['name']+'_pred' for model in models]

    sort_value = model_name + '_' + sort_by

    ranking_ = ranking[ranking[target].isna()]
    ranked = ranking_.sort_values(by=sort_value, ascending=ascending).head(n_best)


    if errors_name:
        for pred, err in zip(ranked[predictions_name].items(), ranked[errors_name].items()):
            att_pred, meas_pred = pred
            att_err, meas_err = err

            offset = width * multiplier
            ax.bar(x + offset, meas_pred, width, 
                label=att_pred, yerr=meas_err, color=intermediates[multiplier], error_kw={'ecolor':accents[multiplier], 'capsize':3})
            multiplier+=1
    else:
    
        for att, meas in ranked[predictions_name].items():
            offset = width * multiplier
            ax.bar(x + offset, meas, width, 
                label=att, color=intermediates[multiplier])
            multiplier+=1

    ax.set_xticks(x+width,ranked['id'])

    ax.set_ylabel(ylabel)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    ylim = max(ylim, np.max(ranked[predictions_name].values+ranked[errors_name].values))

    ax.set_ylim(ranked[predictions_name].values.min()-0.1, ylim)
    ax.set_title(f"Ranking from {model_name.replace('_', ' ')}", loc='left')

    ax.legend(loc='upper right', fontsize=8)

    feature_names = model['features']

    for i, (letter, feature) in enumerate(zip(letters,feature_names)):
        y_pos = 1 - len(feature_names)*0.07 + (len(feature_names) - i - 1) * 0.07
        ax.text(0.01, y_pos, f'$\it{{{letter}}}$: {feature}', color=backgrounds[3], transform=ax.transAxes, verticalalignment='bottom')



    plt.tight_layout()


def add_avg(data, columns, col_name):
    data[col_name] = data.loc[:, columns].mean(axis=1)
    return data


def plot_models_predictions(features, results, models, target, sort_by='ei_rank', ascending=True, n_best=3, ylim=0.5, exclude_from_avg=None):
    selected_models_name = [model['name'] for model in models]
    ranking = compute_ei_models(features, results, models, target=target)

    selected_models_avg = set(selected_models_name)

    if exclude_from_avg:
        selected_models_avg = selected_models_avg.difference(set(exclude_from_avg))

    selected_models_avg = list(selected_models_avg)

    ranking = add_avg(ranking, [name+'_'+sort_by for name in selected_models_avg], 'avg_'+sort_by)




    fig, ax = plt.subplots(len(models)//2+1, 2, figsize=(7+0.7*len(models), 3.5*(1+(len(models))//2)))
    ax = ax.flatten()
    to_plot = models + [{'name':'avg', 'features':[]}]
    
    for i, model in enumerate(to_plot):
        plot_predictions(fig, ax[i], ranking, model, models, sort_by=sort_by, errors_name=[model+'_std' for model in selected_models_name], n_best=n_best, ascending=ascending, target='ddG', ylim=ylim)
    return ranking

def get_models_ee_prediction(ranking, models, T=298, avg_column=False):
    ranking = ranking.copy()

    selected_models_name = [model['name'] for model in models]
    if avg_column:
        selected_models_name.append(avg_column)

    ee_models = add_ee(ranking, [name+'_pred' for name in selected_models_name], T=T)
    ee_models = add_ee_std(ee_models, [name+'_pred_ee' for name in selected_models_name], [name+'_std' for name in selected_models_name], T=T)
    cols = [col for col in ee_models.columns if 'ee' in col] + ['id']
    
    return ee_models[cols]

def add_pred_avg(predictions, models, exclude_from_avg=None):
    #total variance

    predictions = predictions.copy()

    selected_models_name = [model['name'] for model in models]

    if exclude_from_avg:
        selected_models_name = list(set(selected_models_name).difference(set(exclude_from_avg)))


    pred_col = [name+'_pred' for name in selected_models_name]
    std_col = [name+'_std' for name in selected_models_name]

    #law of total variance: Y = sumX: Var(Y) = E(Var(Y)) + Var(E(Y))

    
    total_var = np.mean(predictions[std_col].values**2, axis=1) + np.var(predictions[pred_col], axis=1)

    predictions['avg_pred'] = np.mean(predictions[pred_col], axis=1)
    predictions['avg_std'] = np.sqrt(total_var) 




    #BME
    #model_log_likelyhoods = [model['estimator'][-1].scores_[-1] for model in models]

    #w_i = np.exp(model_log_likelyhoods)/(np.sum(np.exp(model_log_likelyhoods)))
    #print(w_i)
    
    #models_ee_prediction['ee_avg'] = np.dot(models_ee_prediction[pred_col].values, w_i)



    return predictions