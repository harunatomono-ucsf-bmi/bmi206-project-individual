"""
build the reaction table for the BMI 206 individual report

do network position metrics add information about FBA-predicted reaction essentiality beyond in- and out-degree?
re-analysis of Kim et al. 2019 (BMC Bioinformatics 20:328), Fig. 3

input:  data/12859_2019_2897_MOESM2_ESM.xlsx   supplement of the paper, one directed reaction graph per species (adjacency matrix)
        data/v2019/*.xml.gz                    legacy BiGG SBML models of the five species (for FBA essentiality)
output: results/final/reaction_table.csv             one row per graph reaction that has an FBA outcome, read by code/essentiality_figures.py

columns: in_deg, out_deg, deg_total, betweenness, clustering, bridging_coef, bridging_centrality (metrics as defined in the
paper), cascade_number and leading_cascade (code/cascade.py), species, model_reaction (the model reaction matched to the graph
reaction), manual_match, essential (0/1, FBA knockout growth < 5% of wild type) and community (Louvain community of the
undirected graph, used for cluster-robust standard errors).

reactions of the graph that have no reaction in the model (10 in total) keep their metrics in the graph, but have no
essentiality outcome and are left out of the table.
"""
import argparse
from pathlib import Path

import cobra
import networkx as nx
import numpy as np
import pandas as pd

import cascade # code/cascade.py, python port of the authors' cascade.m

PROJECT_DIR = Path(__file__).resolve().parents[1]
BIGGMODEL_DIR = PROJECT_DIR / 'data' / 'v2019' # legacy BiGG models
SUPP_DATA = PROJECT_DIR / 'data' / '12859_2019_2897_MOESM2_ESM.xlsx'
OUT_FILE = PROJECT_DIR / 'results' / 'final' / 'reaction_table.csv'

# key: (BiGG model name, sheet name in the supplement)
SPECIES = {
    'ecoli': ('iJO1366', 'E.coli (iJ01366)'),
    'bsub': ('iYO844', 'B. subtilis (iYO844)'),
    'gmet': ('iAF987', 'G. metallireducens (iAF987)'),
    'kpneu': ('iYL1228', 'K. pneumoniae (iYL1228)'),
    'scer': ('iMM904', 'S. cerevisiae (iMM904)'),
}

GROWTH_THRESH = 0.05 # essential if knockout growth is below 5% of wild type, as in the paper
RANDOM_SEED = 206 # Louvain communities

# reaction and arc counts of the graphs, Table 1 of the paper
TABLE1 = {'ecoli': (1251, 9099), 'bsub': (748, 6489), 'gmet': (900, 8049), 'kpneu': (1137, 8084), 'scer': (881, 10460)}

# graph reactions without the exact ID in the model: the old BiGG IDs had a trailing i / r (irreversible / reversible).
# the K. pneumoniae reactions ACACT2r-ACACT7r have no counterpart in the model, so they are not matched
MANUAL_MATCHES = {
    'ecoli': {'THRA2i': 'THRA2', 'THRAi': 'THRA', 'PPK2r': 'PPK2', 'SULRi': 'SULR'},
}

# growth objective of each model (the SBML objective of iAF987 is malformed)
BIOMASS = {'ecoli': 'BIOMASS_Ec_iJO1366_core_53p95M', 'bsub': 'BIOMASS_BS_10', 'gmet': 'BIOMASS_Gm_GS15_core_79p20M',
           'kpneu': 'BIOMASS_', 'scer': 'BIOMASS_SC5_notrace'}

# exchange reactions of the nutrients listed in the methods of the paper, the models' default medium must match them
PAPER_MEDIUM = {
    'ecoli': ['EX_ca2_e', 'EX_cl_e', 'EX_co2_e', 'EX_cobalt2_e', 'EX_cbl1_e', 'EX_cu2_e', 'EX_fe2_e', 'EX_fe3_e',
              'EX_glc__D_e', 'EX_h_e', 'EX_h2o_e', 'EX_pi_e', 'EX_k_e', 'EX_mg2_e', 'EX_mn2_e', 'EX_mobd_e',
              'EX_na1_e', 'EX_nh4_e', 'EX_ni2_e', 'EX_o2_e', 'EX_slnt_e', 'EX_sel_e', 'EX_so4_e', 'EX_tungs_e', 'EX_zn2_e'],
    'bsub': ['EX_ca2_e', 'EX_co2_e', 'EX_fe3_e', 'EX_glc__D_e', 'EX_h_e', 'EX_h2o_e', 'EX_pi_e', 'EX_k_e',
             'EX_mg2_e', 'EX_na1_e', 'EX_nh4_e', 'EX_o2_e', 'EX_so4_e'],
    'gmet': ['EX_ac_e', 'EX_cd2_e', 'EX_ca2_e', 'EX_cl_e', 'EX_cro4_e', 'EX_co2_e', 'EX_cobalt2_e', 'EX_cu_e', 'EX_cu2_e',
             'EX_fe2_e', 'EX_fe3_e', 'EX_h_e', 'EX_h2o_e', 'EX_pi_e', 'EX_k_e', 'EX_mg2_e', 'EX_mn2_e', 'EX_mobd_e',
             'EX_n2_e', 'EX_na1_e', 'EX_nh4_e', 'EX_ni2_e', 'EX_so4_e', 'EX_so3_e', 'EX_tungs_e', 'EX_zn2_e'],
    'kpneu': ['EX_ca2_e', 'EX_cl_e', 'EX_co2_e', 'EX_cobalt2_e', 'EX_cu2_e', 'EX_fe2_e', 'EX_fe3_e', 'EX_glc__D_e',
              'EX_h_e', 'EX_h2o_e', 'EX_pi_e', 'EX_k_e', 'EX_mg2_e', 'EX_mn2_e', 'EX_mobd_e', 'EX_na1_e', 'EX_nh4_e',
              'EX_o2_e', 'EX_so4_e', 'EX_tungs_e', 'EX_zn2_e'],
    'scer': ['EX_fe2_e', 'EX_glc__D_e', 'EX_h_e', 'EX_h2o_e', 'EX_pi_e', 'EX_k_e', 'EX_o2_e', 'EX_na1_e', 'EX_nh4_e', 'EX_so4_e'],
}


# ---------------------------------------------------------------------------- graphs
def load_graph(species):
    """directed reaction graph from the supplement, arc i -> j where the matrix has a 1 in row i, column j"""
    df = pd.read_excel(SUPP_DATA, sheet_name=SPECIES[species][1], index_col=[0])
    df.index, df.columns = df.index.str.strip(), df.columns.str.strip() # labels have stray whitespace
    assert df.index.is_unique and df.columns.is_unique, f'reaction IDs are not unique for {species}'
    assert (df.index == df.columns).all(), f'rows and columns of the matrix are not in the same order for {species}'
    G = nx.from_pandas_adjacency(df, create_using=nx.DiGraph)
    assert list(G.nodes) == list(df.index), f'node order does not match the matrix for {species}'
    n_reactions, n_arcs = TABLE1[species]
    assert (G.number_of_nodes(), G.number_of_edges()) == (n_reactions, n_arcs), f'table 1 counts do not match for {species}'
    return G, df.values


def graph_metrics(G):
    """metrics from the paper for every node of a directed graph, as a dataframe indexed by node
    neighbors = in- and out-neighbors, total degree counts a reciprocal pair as two arcs
    clustering = arcs among neighbors / k(k - 1), bridging coefficient = (1 / degree) / sum of (1 / degree of neighbors),
    bridging centrality = betweenness * bridging coefficient"""
    in_deg = pd.Series(dict(G.in_degree()))
    out_deg = pd.Series(dict(G.out_degree()))
    deg_total = in_deg + out_deg
    neighbors = {n: set(G.predecessors(n)) | set(G.successors(n)) for n in G.nodes}

    betweenness = pd.Series(nx.betweenness_centrality(G, normalized=False)) # shortest paths through the node, as counts

    clustering, bridging_coef = {}, {}
    for n in G.nodes:
        k = len(neighbors[n])
        if k < 2:
            clustering[n] = float(k) # one neighbor gives 1, none gives 0
        else:
            n_arcs = sum(G.has_edge(a, b) for a in neighbors[n] for b in neighbors[n] if a != b)
            clustering[n] = n_arcs / (k * (k - 1))
        denominator = sum(1 / deg_total[j] for j in neighbors[n])
        bridging_coef[n] = (1 / deg_total[n]) / denominator if denominator > 0 else 0.0

    metrics = pd.DataFrame({'in_deg': in_deg, 'out_deg': out_deg, 'deg_total': deg_total, 'betweenness': betweenness,
                            'clustering': pd.Series(clustering), 'bridging_coef': pd.Series(bridging_coef)})
    # the paper sets the bridging coefficient to 0 if in- or out-degree is 0, this does not change the bridging
    # centrality because the betweenness of those nodes is already 0
    metrics['bridging_centrality'] = metrics.betweenness * metrics.bridging_coef
    assert (metrics.loc[(metrics.in_deg == 0) | (metrics.out_deg == 0), 'betweenness'] == 0).all()
    return metrics


# ---------------------------------------------------------------------------- crosswalk between graph and model reactions
def match_reactions(species, graph_reactions, model):
    """graph reaction -> model reaction (the same ID unless fixed in MANUAL_MATCHES), only for matched reactions;
    also returns the graph reactions without a counterpart in the model"""
    in_model = {r.id for r in model.reactions}
    unmatched = [r for r in graph_reactions if r not in in_model]
    manual = MANUAL_MATCHES.get(species, {})
    assert set(manual) <= set(unmatched), f'manual match for a reaction that is already in the model for {species}'
    no_match = [r for r in unmatched if r not in manual]
    crosswalk = {r: manual.get(r, r) for r in graph_reactions if r not in no_match}
    assert len(set(crosswalk.values())) == len(crosswalk), f'model reactions matched twice for {species}'
    assert all(r in in_model for r in crosswalk.values()), f'matched reaction not in the model for {species}'
    return crosswalk, no_match


# ---------------------------------------------------------------------------- FBA essentiality
def knockout_essentiality(species, model):
    """essential (bool) for every reaction of the model: growth after the knockout is below GROWTH_THRESH of wild type,
    or the knockout is infeasible"""
    open_uptake = {r.id for r in model.exchanges if r.lower_bound < 0}
    assert open_uptake == set(PAPER_MEDIUM[species]), f'default medium differs from the paper for {species}: {open_uptake ^ set(PAPER_MEDIUM[species])}'

    model = model.copy()
    for r in model.reactions: # legacy files use +-999999 for unbounded, glpk gets stuck on some knockouts of iAF987
        r.bounds = (max(r.lower_bound, -1000), min(r.upper_bound, 1000))
    model.objective = BIOMASS[species]
    model.reactions.get_by_id(BIOMASS[species]).bounds = (0, 1000) # the biomass reaction of iAF987 is fixed to 0
    model.solver.configuration.presolve = True

    wild_type = model.slim_optimize()
    assert wild_type > 0, f'no wild-type growth for {species}'
    growth = {}
    for r in model.reactions:
        with model: # the knockout is undone when leaving the context
            r.knock_out()
            growth[r.id] = model.slim_optimize(error_value=np.nan) # infeasible gives nan
    growth = pd.Series(growth)
    print(f'{species}: wild-type growth {wild_type:.4f}')
    return growth.isna() | (growth < GROWTH_THRESH * wild_type)


# ---------------------------------------------------------------------------- reaction table
def species_table(species):
    G, adjacency = load_graph(species)
    model = cobra.io.read_sbml_model(BIGGMODEL_DIR / f'{SPECIES[species][0]}.xml.gz')
    graph_reactions = list(G.nodes)

    table = graph_metrics(G)
    sets = cascade.cascade_sets(adjacency)
    table['cascade_number'] = cascade.cascade_numbers(sets)
    table['leading_cascade'] = cascade.leading_cascade_nodes(sets)
    table.index.name = 'reaction'
    table['species'] = species

    crosswalk, no_match = match_reactions(species, graph_reactions, model)
    essential = knockout_essentiality(species, model)
    table['model_reaction'] = table.index.map(crosswalk)
    table['manual_match'] = table.model_reaction.notna() & (table.index != table.model_reaction)
    table['essential'] = table.model_reaction.map(essential).astype(float) # nan if the reaction has no match in the model

    communities = nx.community.louvain_communities(G.to_undirected(), seed=RANDOM_SEED)
    community_of = {r: i for i, members in enumerate(communities) for r in members}
    table['community'] = table.index.map(community_of)

    assert set(table[table.essential.isna()].index) == set(no_match)
    print(f'{species}: {len(table)} graph reactions, {len(no_match)} without a match in the model {no_match}, '
          f'{int(table.essential.sum())} of {table.essential.notna().sum()} matched reactions essential')
    return table.reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', default=OUT_FILE, type=Path, help='output csv (default: results/reaction_table.csv)')
    args = parser.parse_args()

    table = pd.concat([species_table(species) for species in SPECIES], ignore_index=True)
    table = table[table.essential.notna()].astype({'essential': int}).reset_index(drop=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(f'\n{len(table)} reactions written to {args.out}')
    print(table.groupby('species', sort=False).agg(n=('essential', 'size'), n_essential=('essential', 'sum'),
                                                   n_communities=('community', 'nunique')).to_string())


if __name__ == '__main__':
    main()
