"""
final figure for the BMI 206 individual report

do network position metrics add information about FBA-predicted reaction essentiality beyond in- and out-degree?
re-analysis of Kim et al. 2019 (BMC Bioinformatics 20:328), Fig. 3

input:  results/final/reaction_table.csv, written by code/essentiality_reactions.py (one row per graph reaction with an outcome)
output: results/final/
    a_binning.png       binned correlation (the paper's Fig. 3 statistic) vs. number and type of bins, E. coli
    a_binning_all_species.png   the same for all five species (supplement, not in the final figure)
    b_aic.png           AIC of every subset of the four metrics (degree always in), +/- table on the left
    c_correlation.png   Spearman correlation between predictors, mean over the five species
    d_effects.png       odds ratios per SD in the AIC-preferred model, per species and pooled
    final.png             the four panels assembled with panel letters
    tables/*.csv                   every number shown in the figure and quoted in the report

binning is used only in panel A, to show how the paper's binned statistic behaves. every model is fit on individual
reactions: logistic regression of essential (0/1) on log1p-transformed, z-scored predictors within each species.
confidence intervals are cluster-robust over Louvain communities (column `community`), so reactions in the same
part of the network are not treated as independent.
"""
import argparse
import itertools
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = PROJECT_DIR / 'results' / 'final' / 'reaction_table.csv'
OUT_DIR = PROJECT_DIR / 'results' / 'final'

# ---------------------------------------------------------------------------- style
RED_BLUE = 'seismic' # diverging scale (correlation heatmap)
CAT = 'Dark2' # categorical colors
CAT_LIGHT = 'Set2' # lighter partner of each categorical color, same index
TEXT_COLOR = 'black' # text, axes, ticks and reference lines
LIGHT_TEXT_COLOR = 'black'
STRIP_SIZE = 10 # facet labels (smaller than the slides, the panels are small in the final figure)
BASE_SIZE = 9


def pal(name, i):
    """hex color number i (from 0) of a qualitative palette"""
    return mpl.colors.to_hex(mpl.colormaps[name].colors[i])


BLUE = pal(CAT, 2) # highlights the paper's own statistic

# species names and order, used by every plot with one panel or row per species
PANELS = {'ecoli': 'E. coli', 'bsub': 'B. subtilis', 'gmet': 'G. metallireducens',
          'kpneu': 'K. pneumoniae', 'scer': 'S. cerevisiae'}

# predictors: column -> display name, in the order used by every panel
PREDICTORS = {'in_deg': 'in-degree', 'out_deg': 'out-degree', 'betweenness': 'betweenness centrality',
              'bridging_centrality': 'bridging centrality', 'cascade_number': 'cascade number',
              'clustering': 'clustering coefficient'}
DEGREE = ['z_in_deg', 'z_out_deg'] # always in the model, this is what the metrics are tested against
CANDIDATES = ['z_cascade_number', 'z_bridging_centrality', 'z_betweenness', 'z_clustering'] # the four metrics
ABBR = {'z_cascade_number': 'CN', 'z_bridging_centrality': 'BrC', 'z_betweenness': 'BC', 'z_clustering': 'CC'}
ALL_SPECIES = 'pooled'

TERM_COLORS = {'in-degree': pal(CAT, 4), 'out-degree': pal(CAT, 7),
               'cascade number': pal(CAT, 1), 'betweenness centrality': pal(CAT, 2),
               'bridging centrality': pal(CAT, 0), 'clustering coefficient': pal(CAT, 3)}
GROUPS = {'degree only': pal(CAT, 0), 'other': 'darkgrey', 'best by AIC': pal(CAT, 3)}

# panel sizes in inches (width, height), the final figure stacks A / B / C+D
SIZE_A, SIZE_B, SIZE_C, SIZE_D = (10, 2.9), (10, 3.6), (4.2, 3.7), (5.8, 3.7)
SIZE_A_ALL = (10, 9) # panel A for all five species (supplement)
DPI = 300

# binned statistic of Fig. 3 (panel A only): metrics, the r the paper reports, and the binning read off Fig. 3
# (log10 of max(x, 1)? , bin width, label of the first bin); reproduces the paper's r to two decimals
FIG3 = {'bridging_centrality': (0.87, True, 0.5, 0.0), 'betweenness': (0.82, True, 0.5, 0.0),
        'clustering': (-0.86, False, 0.1, 0.1), 'deg_total': (0.21, True, 0.25, 0.25)}
FIG3_NAMES = {'bridging_centrality': 'bridging centrality', 'betweenness': 'betweenness centrality',
              'clustering': 'clustering coefficient', 'deg_total': 'total degree'}
N_BINS = range(4, 31) # numbers of bins tried in panel A
SCHEMES = {'width': 'equal-width bins', 'count': 'equal-count bins'}
UNBINNED = {'reaction_spearman': 'Spearman ρ (no binning)', 'reaction_pearson': 'Pearson r (no binning)'} # correlation over individual reactions


# ---------------------------------------------------------------------------- data
def load_data(path=DATA_FILE):
    """reaction table with log1p-transformed (except clustering), z-scored predictors within each species"""
    data = pd.read_csv(path)
    data = data[data.essential.notna()].astype({'essential': int})
    out = []
    for species in PANELS:
        d = data[data.species == species].copy()
        for col in PREDICTORS:
            x = d[col] if col == 'clustering' else np.log1p(d[col])
            d['z_' + col] = (x - x.mean()) / x.std()
        out.append(d)
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------------------- logistic regression
def fit_logit(d, cols, cluster='community'):
    """logistic regression of essential on the columns (plus intercept) by Newton steps
    returns coefficients, model-based and cluster-robust standard errors, log-likelihood, AIC and fitted probabilities"""
    X = np.column_stack([np.ones(len(d)), d[cols].to_numpy(float)])
    y = d.essential.to_numpy(float)
    beta = np.zeros(X.shape[1])
    for _ in range(100):
        p = 1 / (1 + np.exp(-(X @ beta)))
        step = np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X, X.T @ (y - p))
        beta += step
        if np.abs(step).max() < 1e-10:
            break
    eta = X @ beta
    p = 1 / (1 + np.exp(-eta))
    bread = np.linalg.inv((X * (p * (1 - p))[:, None]).T @ X)

    # cluster-robust (sandwich) covariance: score contributions summed within each cluster, with the usual small-sample factor
    groups = d[cluster].to_numpy()
    scores = X * (y - p)[:, None]
    meat = sum(np.outer(s, s) for s in (scores[groups == g].sum(axis=0) for g in np.unique(groups)))
    n, k, n_groups = len(y), X.shape[1], len(np.unique(groups))
    robust = n_groups / (n_groups - 1) * (n - 1) / (n - k) * bread @ meat @ bread

    loglik = np.sum(y * eta - np.logaddexp(0, eta))
    names = ['const'] + list(cols)
    return {'beta': pd.Series(beta, names), 'se': pd.Series(np.sqrt(np.diag(bread)), names),
            'se_cluster': pd.Series(np.sqrt(np.diag(robust)), names), 'loglik': loglik,
            'aic': 2 * k - 2 * loglik, 'fitted': p}


def auc(y, score):
    """area under the ROC curve from ranks (probability that an essential reaction scores higher than a non-essential one)"""
    ranks = scipy.stats.rankdata(score)
    n1 = y.sum()
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def random_effects(log_or, se):
    """DerSimonian-Laird pooled log odds ratio, its standard error and I^2"""
    w = 1 / se ** 2
    fixed = np.sum(w * log_or) / np.sum(w)
    q = np.sum(w * (log_or - fixed) ** 2)
    k = len(log_or)
    tau2 = max(0, (q - (k - 1)) / (np.sum(w) - np.sum(w ** 2) / np.sum(w)))
    w_re = 1 / (se ** 2 + tau2)
    return np.sum(w_re * log_or) / np.sum(w_re), np.sqrt(1 / np.sum(w_re)), (max(0, (q - (k - 1)) / q) if q > 0 else 0.0)


def short(subset):
    """label of a subset of metrics, e.g. ('z_cascade_number', 'z_betweenness') -> 'CN+BC', in ABBR order"""
    return '+'.join(ABBR[c] for c in CANDIDATES if c in subset) or 'degree only'


# ---------------------------------------------------------------------------- analyses
def binning_table(data):
    """panel A: Pearson r between bin center and fraction essential for every number of bins and both bin types, per species,
    plus the correlation over individual reactions (no bins) for reference; for E. coli also the paper's own binning"""
    rows, refs = [], []
    for species in PANELS:
        d = data[data.species == species]
        y = d.essential
        for metric, (paper_r, use_log, step, first) in FIG3.items():
            x = np.log10(np.maximum(d[metric], 1)) if use_log else d[metric]
            for scheme in SCHEMES:
                for n_bins in N_BINS:
                    bins = pd.cut(x, n_bins) if scheme == 'width' else pd.qcut(x.rank(method='first'), n_bins)
                    g = pd.DataFrame({'bin': bins, 'x': x, 'y': y}).groupby('bin', observed=True)
                    b = g.agg(center=('x', 'mean'), frac=('y', 'mean'), n=('y', 'size'))
                    rows.append({'species': species, 'metric': metric, 'scheme': scheme, 'n_bins': n_bins, 'bins_used': len(b),
                                 'min_bin_n': b.n.min(), 'r': scipy.stats.pearsonr(b.center, b.frac)[0]})
            ref = {'species': species, 'metric': metric, 'reaction_spearman': scipy.stats.spearmanr(d[metric], y)[0],
                   'reaction_pearson': scipy.stats.pearsonr(x, y)[0], # same x as the bins (log10 where the paper uses it)
                  
                   'paper_r': np.nan, 'paper_bins_r': np.nan, 'paper_n_bins': np.nan}
            if species == 'ecoli': # the paper's binning: bins of a fixed width named by their upper edge, the last bin takes everything above
                top = np.round(x.max() / step) * step
                labels = np.round(np.arange(first, top + step / 2, step), 10)
                edges = np.concatenate([[first - step], labels[:-1], [np.inf]])
                b = pd.DataFrame({'bin': pd.cut(x, edges, labels=labels, include_lowest=True), 'y': y}).groupby('bin', observed=True).y.mean()
                ref.update(paper_r=paper_r, paper_bins_r=scipy.stats.pearsonr(b.index.astype(float), b.values)[0], paper_n_bins=len(b))
            refs.append(ref)
    return pd.DataFrame(rows), pd.DataFrame(refs)


def correlation_table(data):
    """panel C: Spearman correlation between every pair of predictors in each species, and the mean / range over species"""
    rows = []
    for species in PANELS:
        corr = data[data.species == species][list(PREDICTORS)].corr(method='spearman')
        for a, b in itertools.combinations_with_replacement(PREDICTORS, 2):
            rows.append({'species': species, 'a': a, 'b': b, 'rho': corr.loc[a, b]})
    per_species = pd.DataFrame(rows)
    summary = per_species.groupby(['a', 'b'], sort=False).rho.agg(['mean', 'min', 'max']).reset_index()
    return per_species, summary


def subsets_table(data):
    """panel B: AIC of every subset of the four metrics (degree always in), per species"""
    rows = []
    for species in PANELS:
        d = data[data.species == species]
        for k in range(len(CANDIDATES) + 1):
            for subset in itertools.combinations(CANDIDATES, k):
                res = fit_logit(d, DEGREE + list(subset))
                rows.append({'species': species, 'subset': short(subset), 'n_metrics': k, 'aic': res['aic'],
                             'auc': auc(d.essential.to_numpy(), res['fitted'])})
    t = pd.DataFrame(rows)
    t['delta_aic_deg'] = t.aic - t.species.map(t[t.subset == 'degree only'].set_index('species').aic) # < 0 = better than degree only
    t['delta_aic_best'] = t.aic - t.groupby('species').aic.transform('min') # 0 = best subset of that species
    t['akaike_weight'] = np.exp(-t.delta_aic_best / 2) / t.assign(w=np.exp(-t.delta_aic_best / 2)).groupby('species').w.transform('sum')
    t['best'] = t.delta_aic_best == 0
    return t


def pooled_subsets_table(data):
    """panel B, last panel: one logistic regression on all reactions of the five species (a separate intercept per species,
    slopes shared), AIC of every subset of the four metrics with degree always in"""
    d = data.copy()
    dummies = []
    for species in list(PANELS)[1:]:
        d['sp_' + species] = (d.species == species).astype(float)
        dummies.append('sp_' + species)
    rows = []
    for k in range(len(CANDIDATES) + 1):
        for subset in itertools.combinations(CANDIDATES, k):
            res = fit_logit(d, dummies + DEGREE + list(subset))
            rows.append({'subset': short(subset), 'n_metrics': k, 'aic': res['aic'],
                         'auc': auc(d.essential.to_numpy(), res['fitted'])})
    t = pd.DataFrame(rows)
    t['delta_aic_deg'] = t.aic - t[t.subset == 'degree only'].aic.iloc[0]
    t['best'] = t.aic == t.aic.min()
    return t


def information_table(subsets):
    """information each metric adds, as the drop in AIC:
    'added to degree' = AIC(degree) - AIC(degree + metric), 'unique' = AIC(all four without the metric) - AIC(all four);
    importance = summed Akaike weight of every subset that contains the metric"""
    rows = []
    full = short(CANDIDATES)
    for species in PANELS:
        s = subsets[subsets.species == species].set_index('subset')
        for c in CANDIDATES:
            rows.append({'species': species, 'metric': ABBR[c],
                         'added_to_degree': s.loc['degree only', 'aic'] - s.loc[short([c]), 'aic'],
                         'unique': s.loc[short([m for m in CANDIDATES if m != c]), 'aic'] - s.loc[full, 'aic'],
                         'importance': s[[ABBR[c] in label.split('+') for label in s.index]].akaike_weight.sum()})
    return pd.DataFrame(rows)


def consensus_subset(subsets):
    """the subset with the lowest AIC summed over the five species (one model that can be compared across species)"""
    summed = subsets.groupby('subset').aic.sum()
    return summed.idxmin(), (summed - summed.min()).sort_values()


def effects_table(data, subset_label):
    """panel D: odds ratio per SD of every term of the chosen model, per species (cluster-robust 95% CI) and pooled"""
    cols = DEGREE + [c for c in CANDIDATES if ABBR[c] in subset_label.split('+')]
    rows = []
    for species in PANELS:
        res = fit_logit(data[data.species == species], cols)
        for c in cols:
            rows.append({'species': species, 'term': c, 'log_or': res['beta'][c],
                         'se': res['se'][c], 'se_cluster': res['se_cluster'][c]})
    t = pd.DataFrame(rows)
    pooled = []
    for c, g in t.groupby('term', sort=False):
        est, se, i2 = random_effects(g.log_or.to_numpy(), g.se_cluster.to_numpy())
        pooled.append({'species': 'pooled', 'term': c, 'log_or': est, 'se': np.nan, 'se_cluster': se, 'I2': i2})
    t = pd.concat([t, pd.DataFrame(pooled)], ignore_index=True)
    t['or'] = np.exp(t.log_or)
    t['lo'], t['hi'] = np.exp(t.log_or - 1.96 * t.se_cluster), np.exp(t.log_or + 1.96 * t.se_cluster)
    t['lo_naive'], t['hi_naive'] = np.exp(t.log_or - 1.96 * t.se), np.exp(t.log_or + 1.96 * t.se)
    return t


# ---------------------------------------------------------------------------- plots
def plots(tables, consensus):
    import plotnine as pn
    from plotnine.composition import Beside

    no_fill = pn.element_rect(fill='none', color='none')
    pn.theme_set(pn.theme_classic(base_size=BASE_SIZE) + pn.theme(
        plot_background=no_fill, panel_background=no_fill, legend_background=no_fill, legend_key=no_fill,
        strip_background=no_fill, text=pn.element_text(color=TEXT_COLOR), axis_text=pn.element_text(color=TEXT_COLOR),
        axis_line=pn.element_line(color=TEXT_COLOR), axis_ticks=pn.element_line(color=TEXT_COLOR),
        strip_text=pn.element_text(size=STRIP_SIZE)))

    def save(fig, name, size):
        fig.save(OUT_DIR / f'{name}.png', width=size[0], height=size[1], dpi=DPI, transparent=True, verbose=False)

    # ------------------------------------------------------------ A: binned r depends on the binning (E. coli; all species as a supplement)
    order = [FIG3_NAMES[m] for m in FIG3]
    binned = tables['binning'].assign(panel=lambda t: pd.Categorical(t.metric.map(FIG3_NAMES), categories=order),
                                      scheme=lambda t: pd.Categorical(t.scheme.map(SCHEMES), categories=list(SCHEMES.values())),
                                      species=lambda t: pd.Categorical(t.species.map(PANELS), categories=list(PANELS.values())))
    refs = tables['binning_ref'].assign(panel=lambda t: pd.Categorical(t.metric.map(FIG3_NAMES), categories=order),
                                        species=lambda t: pd.Categorical(t.species.map(PANELS), categories=list(PANELS.values())))

    def binning_plot(species_list):
        b, r = binned[binned.species.isin(species_list)], refs[refs.species.isin(species_list)]
        facet = pn.facet_wrap('~panel', nrow=1) if len(species_list) == 1 else pn.facet_grid('species~panel')
        r = r.melt(id_vars=['species', 'panel'], value_vars=['reaction_spearman', 'reaction_pearson'], var_name='stat', value_name='r')
        r['stat'] = pd.Categorical(r.stat.map(UNBINNED), categories=list(UNBINNED.values()))
        return (
            pn.ggplot(b, pn.aes('n_bins', 'r'))
            + pn.geom_hline(pn.aes(yintercept='r', color='stat'), data=r, linetype='dashed')
            + pn.geom_line(pn.aes(color='scheme'), size=0.7)
            + pn.scale_color_manual(values={**dict(zip(SCHEMES.values(), [TEXT_COLOR, 'darkgrey'])),
                                            UNBINNED['reaction_spearman']: GROUPS['best by AIC'], UNBINNED['reaction_pearson']: pal(CAT, 0)})
            + pn.scale_y_continuous(limits=(-1, 1), breaks=[-1, -0.5, 0, 0.5, 1])
            + facet
            + pn.labs(x='number of bins', y='correlation coefficient\nfraction essential vs. metric', color='')
            + pn.theme(legend_position='bottom')
        )
    save(binning_plot([PANELS['ecoli']]), 'a_binning', SIZE_A)
    save(binning_plot(list(PANELS.values())), 'a_binning_all_species', SIZE_A_ALL)

    # ------------------------------------------------------------ B: AIC of every subset, +/- table on the left
    subsets = tables['subsets'].copy()
    raw_order = sorted(subsets.subset.unique(), key=lambda s: (0 if s == 'degree only' else len(s.split('+')),
                                                              [list(ABBR.values()).index(m) for m in s.split('+') if m in ABBR.values()]))
    rows = pd.Categorical(subsets.subset, categories=raw_order[::-1]) # reversed, a discrete axis starts at the bottom
    subsets['row'] = rows
    # sixth panel: one logistic regression on the reactions of all five species pooled (separate intercepts, shared slopes)
    total = tables['pooled_subsets'].assign(species=ALL_SPECIES)
    subsets = pd.concat([subsets.assign(species=subsets.species.map(PANELS)), total], ignore_index=True)
    subsets['row'] = pd.Categorical(subsets.subset, categories=raw_order[::-1])
    subsets['group'] = pd.Categorical(np.where(subsets.subset == 'degree only', 'degree only',
                                      np.where(subsets.best, 'best by AIC', 'other')), categories=list(GROUPS))
    subsets['species'] = pd.Categorical(subsets.species, categories=list(PANELS.values()) + [ALL_SPECIES])
    small_strip = pn.theme(strip_text=pn.element_text(size=STRIP_SIZE))

    signs = pd.DataFrame([{'subset': s, 'metric': m, 'in_model': m in s.split('+')} for s in raw_order for m in ABBR.values()])
    signs['row'] = pd.Categorical(signs.subset, categories=raw_order[::-1])
    signs['metric'] = pd.Categorical(signs.metric, categories=list(ABBR.values()))
    signs['sign'] = np.where(signs.in_model, '+', '−')
    signs['header'] = ' ' # blank strip, so the table lines up with the species panels
    table_panel = (
        pn.ggplot(signs, pn.aes('metric', 'row'))
        + pn.geom_text(pn.aes(label='sign', color='in_model'), size=9)
        + pn.scale_color_manual({True: TEXT_COLOR, False: 'darkgrey'})
        + pn.facet_wrap('~header') + pn.labs(x=' ', y='')
        + pn.theme(legend_position='none', axis_text_y=pn.element_blank(), axis_ticks_major_y=pn.element_blank(),
                   axis_line=pn.element_blank(), axis_ticks=pn.element_blank(), axis_text_x=pn.element_text(size=8),
                   figure_size=SIZE_B)
        + small_strip
    )

    def few_breaks(limits):
        """about 3 round ticks, so neighboring narrow panels do not run into each other"""
        raw = (limits[1] - limits[0]) / 2
        base = 10 ** np.floor(np.log10(raw))
        step = base * (1 if raw / base < 2.5 else 2.5 if raw / base < 5 else 5)
        return np.arange(np.ceil(limits[0] / step) * step, limits[1] + 1e-9, step)

    panels = [table_panel]
    for i, species in enumerate(list(PANELS.values()) + [ALL_SPECIES]):
        d = subsets[subsets.species == species]
        panels.append(
            pn.ggplot(d, pn.aes('row', 'delta_aic_deg', color='group'))
            + pn.geom_hline(yintercept=0, linetype='dashed', color=LIGHT_TEXT_COLOR)
            + pn.geom_linerange(pn.aes(ymin=0, ymax='delta_aic_deg'), size=0.8)
            + pn.geom_point(size=1.6)
            + pn.coord_flip() + pn.facet_wrap('~species') + pn.scale_color_manual(GROUPS)
            + pn.scale_y_continuous(breaks=few_breaks)
            + pn.labs(x='', y='ΔAIC vs. degree only' if i == len(PANELS) // 2 else ' ') # label only the middle panel
            + pn.theme(legend_position='none', axis_text_y=pn.element_blank(), axis_ticks_major_y=pn.element_blank(),
                       axis_line_y=pn.element_blank(), axis_text_x=pn.element_text(size=7), figure_size=SIZE_B)
            + small_strip
        )
    fig_b = Beside(panels)
    with mpl.rc_context(pn.theme_classic().rcParams): # composed figures do not pick up the theme font on their own
        fig_b_mpl = fig_b.draw() # Compose.save() ignores transparent=True, so save the matplotlib figure directly
        for ext in ['png']:
            fig_b_mpl.savefig(OUT_DIR / f'b_aic.{ext}', dpi=DPI, transparent=True)
        plt.close(fig_b_mpl)

    # ------------------------------------------------------------ C: correlation between predictors (mean over species)
    corr = tables['correlation_summary'].copy()
    names = list(PREDICTORS.values())
    corr['a'], corr['b'] = corr.a.map(PREDICTORS), corr.b.map(PREDICTORS) # a comes before b in PREDICTORS
    corr = corr[corr.a != corr.b]
    corr['txt'] = np.where(corr['mean'].abs() > 0.5, 'white', TEXT_COLOR)
    fig_c = (
        pn.ggplot(corr, pn.aes('a', 'b', fill='mean')) # x = earlier predictor, y = later one: the lower triangle
        + pn.geom_tile(color='white', size=0.5)
        + pn.geom_text(pn.aes(label='mean', color='txt'), format_string='{:.2f}', size=7)
        + pn.scale_fill_cmap(RED_BLUE, limits=(-1, 1), breaks=[-1, 0, 1])
        + pn.scale_color_identity()
        + pn.scale_x_discrete(limits=names[:-1]) + pn.scale_y_discrete(limits=names[1:][::-1])
        + pn.coord_fixed()
        + pn.labs(x='', y='', fill='mean\nSpearman ρ')
        + pn.theme(axis_text_x=pn.element_text(rotation=45, hjust=1), axis_line=pn.element_blank(),
                   axis_ticks=pn.element_blank(), legend_title=pn.element_text(size=7), legend_text=pn.element_text(size=7))
    )
    save(fig_c, 'c_correlation', SIZE_C)

    # ------------------------------------------------------------ D: odds ratios per SD in the consensus model
    eff = tables['effects'].copy()
    eff['term_name'] = eff.term.str.replace('z_', '', n=1).map(PREDICTORS)
    term_order = [PREDICTORS[c[2:]] for c in DEGREE + CANDIDATES if c in set(eff.term)]
    eff['term_name'] = pd.Categorical(eff.term_name, categories=term_order[::-1]) # reversed so the legend order reads top-down after coord_flip
    eff['species'] = pd.Categorical(eff.species.map({**PANELS, 'pooled': 'pooled'}),
                                    categories=(['pooled'] + list(PANELS.values())[::-1])) # pooled at the bottom
    eff['estimate'] = np.where(eff.species == 'pooled', 'pooled', 'species')
    dodge = pn.position_dodge(width=0.7)
    fig_d = (
        pn.ggplot(eff, pn.aes('species', 'or', color='term_name', shape='estimate'))
        + pn.annotate('rect', xmin=0.4, xmax=1.5, ymin=eff.lo.min() / 1.15, ymax=eff.hi.max() * 1.15, fill='lightgrey', alpha=0.5) # shades the pooled row
        + pn.geom_hline(yintercept=1, linetype='dashed', color=TEXT_COLOR)
        + pn.geom_linerange(pn.aes(ymin='lo', ymax='hi'), position=dodge)
        + pn.geom_point(position=dodge, size=1.8)
        + pn.scale_x_discrete() # the numeric vline xintercept would otherwise make x continuous
        + pn.scale_y_log10(breaks=[0.5, 0.75, 1, 1.5, 2, 3], expand=(0, 0)) # no padding, so the grey band reaches the axes
        + pn.scale_color_manual(values={t: TERM_COLORS[t] for t in term_order}, breaks=term_order)
        + pn.scale_shape_manual(values={'species': 'o', 'pooled': 'D'}, guide=None)
        + pn.coord_flip()
        + pn.labs(x='', y='odds ratio of essentiality per SD\n(95% CI, cluster-robust)', color='',
                  title=f'degree + {" + ".join(PREDICTORS[c[2:]] for c in CANDIDATES if ABBR[c] in consensus.split("+"))}')
        + pn.guides(color=pn.guide_legend(ncol=2))
        + pn.theme(legend_position='bottom', plot_title=pn.element_text(size=BASE_SIZE),
                   axis_text_y=pn.element_text(style='italic'))
    )
    save(fig_d, 'd_effects', SIZE_D)


def assemble(out_dir=OUT_DIR):
    """put the four saved panels into one figure (A / B / C + D) with panel letters"""
    files = {k: out_dir / f'{k.lower()}_{n}.png' for k, n in
             [('A', 'binning'), ('B', 'aic'), ('C', 'correlation'), ('D', 'effects')]}
    width = SIZE_A[0]
    heights = [SIZE_A[1], SIZE_B[1], SIZE_C[1]]
    fig = plt.figure(figsize=(width, sum(heights)))
    grid = fig.add_gridspec(3, 2, height_ratios=heights, width_ratios=[SIZE_C[0], SIZE_D[0]], hspace=0.02, wspace=0.0)
    slots = {'A': grid[0, :], 'B': grid[1, :], 'C': grid[2, 0], 'D': grid[2, 1]}
    for letter, slot in slots.items():
        ax = fig.add_subplot(slot)
        ax.imshow(plt.imread(files[letter]))
        ax.set_axis_off()
        ax.text(0, 1, letter, transform=ax.transAxes, fontsize=14, fontweight='bold', color=TEXT_COLOR,
                va='top', ha='left', family='Arial' if 'Arial' in {f.name for f in mpl.font_manager.fontManager.ttflist} else None)
    fig.subplots_adjust(0, 0, 1, 1)
    for ext in ['png']:
        fig.savefig(out_dir / f'fig_final.{ext}', dpi=DPI, transparent=True)
    plt.close(fig)


# ---------------------------------------------------------------------------- main
def main():
    global OUT_DIR
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--no-plots', action='store_true', help='write the tables only')
    parser.add_argument('--data', default=DATA_FILE, type=Path)
    parser.add_argument('--out', default=OUT_DIR, type=Path)
    args = parser.parse_args()
    OUT_DIR = args.out
    (OUT_DIR / 'tables').mkdir(parents=True, exist_ok=True)

    data = load_data(args.data)
    binning, binning_ref = binning_table(data)
    corr_species, corr_summary = correlation_table(data)
    subsets = subsets_table(data)
    pooled_subsets = pooled_subsets_table(data)
    information = information_table(subsets)
    consensus, summed = consensus_subset(subsets)
    effects = effects_table(data, consensus)
    tables = {'binning': binning, 'binning_ref': binning_ref, 'correlation_species': corr_species,
              'correlation_summary': corr_summary, 'subsets': subsets, 'pooled_subsets': pooled_subsets, 'information': information,
              'summed_aic': summed.rename('delta_summed_aic').reset_index(), 'effects': effects}
    for name, t in tables.items():
        t.to_csv(OUT_DIR / 'tables' / f'{name}.csv', index=False)

    # the numbers quoted in the report
    print('panel A: per-reaction Spearman and Pearson (no bins) and the range of binned r over bin choices; the paper binning is E. coli only')
    rng = binning.groupby(['species', 'metric']).r.agg(['min', 'max'])
    print(binning_ref.set_index(['species', 'metric']).join(rng).round(2).to_string())
    print('\npanel B: best subset per species')
    print(subsets[subsets.best].set_index('species')[['subset', 'delta_aic_deg', 'auc']].round(3).to_string())
    print('pooled fit, best subset by AIC:', pooled_subsets[pooled_subsets.best].subset.iloc[0],
          '| next:', pooled_subsets.sort_values('aic').assign(d=lambda t: t.aic - t.aic.min()).iloc[1:4].set_index('subset').d.round(1).to_dict())
    print('AUC of degree only:', subsets[subsets.subset == 'degree only'].set_index('species').auc.round(3).to_dict())
    print(f'consensus subset (lowest summed AIC): {consensus}; next: {summed.iloc[1:4].round(1).to_dict()}')
    print('\ninformation added (AIC units)')
    print(information.pivot(index='metric', columns='species').round(2)[[(v, s) for v in ['added_to_degree', 'unique', 'importance'] for s in PANELS]].to_string())
    print('\npanel D: odds ratios per SD (cluster-robust 95% CI)')
    print(effects[['species', 'term', 'or', 'lo', 'hi', 'lo_naive', 'hi_naive']].round(2).to_string(index=False))

    if not args.no_plots:
        plots(tables, consensus)
        assemble(OUT_DIR)
        print(f'\nfigures written to {OUT_DIR}')


if __name__ == '__main__':
    main()
