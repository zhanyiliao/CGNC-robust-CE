from collections import defaultdict
from configparser import ConfigParser
from notears.linear import notears_linear
from pathlib import Path
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mutual_info_score
from sklearn.preprocessing import KBinsDiscretizer
import argparse
import joblib
import json
import networkx as nx
import numpy as np
import pandas as pd
import re

from utils import *


def parse_args():
    
    parser = argparse.ArgumentParser(description='Fit and export a CGN model.')

    parser.add_argument('source_dir', type=Path,
                        help='path to the source directory containing training and test datasets')
    parser.add_argument('-s', '--structure', type=str, choices=['NB', 'TAN', 'BAN'], required=True,
                        help='type of graphical structure to use: NB (Naive Bayes), TAN (Tree Augmented Naive Bayes), or BAN (Bayesian Augmented Naive Bayes)')
    parser.add_argument('-o', '--output_dir', type=Path, default=Path('cgn_configs'),
                        help='path to the output directory where the trained model parameters will be saved (default: \"cgn_configs\")')
    parser.add_argument('-k', '--max-parents', type=int, default=None,
                        help='maximum number of parent dependencies per node (only valid when structure is BAN; default: None means no pruning)')

    args = parser.parse_args()

    if not args.source_dir.is_dir():
        raise ValueError('\"%s\" is not a valid directory.' % args.source_dir)

    if args.output_dir.exists() and not args.output_dir.is_dir():
        raise ValueError('\"%s\" exists but is not a directory.' % args.output_dir)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.structure != 'BAN' and args.max_parents is not None:
        parser.error('--max-parents can only be used with structure BAN')

    return args


if __name__ == '__main__':

    args = parse_args()
    
    meta_info = ConfigParser()
    meta_info.read(args.source_dir / 'meta.ini')

    train_df = pd.read_csv(args.source_dir / 'train.csv')
    scaler = joblib.load(args.source_dir / 'scaler.pkl')
    target = meta_info['dataset']['target']
    
    X_train = train_df.drop(columns=[target])
    y_train = train_df[target].values

    nodes = X_train.columns.tolist()
    X_original = pd.DataFrame(scaler.inverse_transform(X_train), columns=nodes)

    if args.structure == 'BAN':

        w_est = notears_linear(X_original.values, 0.01, 'l2')

        if args.max_parents is not None:

            order = np.argsort(-np.abs(w_est), axis=0)
            mask = np.zeros_like(w_est, dtype=bool)
            rows = order[:args.max_parents, :]
            cols = np.arange(w_est.shape[1])[None, :]
            mask[rows, cols] = True
            w_est *= mask

        edges = [(nodes[i], nodes[j]) for i, j in np.ndindex(w_est.shape) if abs(w_est[i, j]) > 1e-3]

    elif args.structure == 'TAN':

        X_discrete = KBinsDiscretizer(n_bins=5, encode='ordinal').fit_transform(X_original)
        mi_y = mutual_info_classif(X_discrete, y_train)

        n = len(nodes)
        mi_matrix = np.zeros((n, n))

        for c in np.unique(y_train):
 
            idx = (y_train == c)
            X_cls = X_discrete[idx]
            weight = np.mean(idx)
        
            for i in range(n):
                for j in range(i + 1, n):
                    mi_matrix[i, j] += weight * mutual_info_score(X_cls[:, i], X_cls[:, j])

        graph = nx.Graph()
        for i in range(n):
            for j in range(i + 1, n):
                graph.add_edge(nodes[i], nodes[j], weight=mi_matrix[i, j])

        mst = nx.maximum_spanning_tree(graph)
        edges = list(nx.bfs_edges(mst, nodes[0]))

    elif args.structure == 'NB':

        edges = list()

    if not edges:
        if args.structure == 'NB':
            print('No feature-to-feature edges exist. This is expected for Naive Bayes.')
        else:
            print('No edges were learned.')
    else:
        print('Learned edges:')
        for child, parents, in build_parent_map(nodes, edges).items():
            for i, parent in enumerate(parents):
                print(' %s %s -> %s' % ('-' if i == 0 else ' ', parent, child))
    print()
    
    parent_map = build_parent_map(nodes, edges)
    parameters = {node: {'intercept': [],
                         'std_dev': [],
                         **({'coefficient': defaultdict(list)} if parent_map[node] else {})}
                  for node in nodes}

    for c in [0, 1]:

        X_cls = X_train[y_train == c]

        for node in nodes:

            pars = parent_map[node]

            if pars:
                reg = LinearRegression().fit(X_cls[pars], X_cls[node])
                intercept = reg.intercept_
                std_dev = np.std(X_cls[node] - reg.predict(X_cls[pars]))
                for par, coef in zip(pars, reg.coef_.tolist()):
                    parameters[node]['coefficient'][par].append(coef)
            else:
                intercept = X_cls[node].mean()
                std_dev = X_cls[node].std()

            parameters[node]['intercept'].append(intercept)
            parameters[node]['std_dev'].append(std_dev)

    # save
    basename = args.source_dir.name
    match = re.match(r"(.+?)_(\d{14})$", basename)

    structure_name = args.structure
    if args.structure == 'BAN' and args.max_parents is not None:
        structure_name += '-%d' % args.max_parents

    file_name = '%s_%s_model.json' % (match.groups()[0], structure_name)
    output_path = args.output_dir / file_name

    with open(output_path, 'w') as f:
        model_info = {'source': str(args.source_dir.resolve()),
                      'structure': args.structure,
                      'target': target,
                      'prior_1': y_train.mean(),
                      'parameters': parameters}
        json.dump(model_info, f, indent=4)

    print('Model parameters saved to: %s' % output_path.resolve())
    print()
