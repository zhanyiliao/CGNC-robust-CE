from gurobipy import GRB
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import random
import time

from BinaryCGN import BinaryCGN
from Solver import Solver
from utils import *


def parse_args():

    parser = argparse.ArgumentParser(description='')

    parser.add_argument('config_path', type=Path,
                        help='')
    parser.add_argument('-th', '--threshold', type=float, default=0.5,
                        help='')
    parser.add_argument('-b', '--budget', type=float, default=0.01,
                        help='')
    parser.add_argument('-tol', '--tolerance', type=float, default=1e-3,
                        help='')
    parser.add_argument('-s', '--shrink_rate', type=float, default=0.5,
                        help='')
    parser.add_argument('-rlx', '--relaxed', action='store_true',
                        help='')
    parser.add_argument('-sec', '--sections', type=int, default=20,
                        help='')
    parser.add_argument('-r', '--random_state', type=int, default=42,
                        help='')
    parser.add_argument('-v', '--verbose', action='store_true',
                        help='')

    args = parser.parse_args()

    return args


if __name__ == '__main__':

    args = parse_args()

    with open(args.config_path, 'r') as f:
        config = json.load(f)
       
    cgn = BinaryCGN(config['parameters'], target=config['target'], prior_1=config['prior_1'])

    # test_df = cgn.simulate(100, random_state=args.random_state)
    train_df = pd.read_csv(Path(config['source']) / 'train.csv')
    test_df = pd.read_csv(Path(config['source']) / 'test.csv')

    X_test = test_df.drop(columns=[config['target']]).values
    predictions = cgn.predict(X_test)
    indices = np.where(predictions < args.threshold)[0]
    np.random.default_rng(args.random_state).shuffle(indices)

    x_train = train_df.drop(columns=[config['target']])
    y_train = train_df[config['target']].values
    init_lbs = x_train[y_train == 0].quantile(0.05).values
    init_ubs = x_train[y_train == 0].quantile(0.95).values
    
    result = [list(), list(), list(), list()]
    print(indices)

    for ind in indices[:25]:

        factual = X_test[ind]

        # print(factual)
        # print(cgn.predict(factual))
    
        solver = Solver(cgn, license_path='gurobi.lic')
        c_factuals, radius_ratio, runtime, mp_obj, ap_obj = solver.solve(factual,
                                                                         threshold=args.threshold,
                                                                         budget=args.budget,
                                                                         tolerance=args.tolerance,
                                                                         init_lbs=init_lbs,
                                                                         init_ubs=init_ubs,
                                                                         shrink_rate=args.shrink_rate,
                                                                         relaxed=args.relaxed,
                                                                         sections=args.sections,
                                                                         verbose=args.verbose)
        # print(c_factuals[-1])
        result[0].append(runtime)
        result[1].append(len(c_factuals))
        result[2].append(radius_ratio)
        result[3].append(mp_obj)

        for r in result:
            print(r)
        
        # time.sleep(5)

    # with open('diabetes_BAN.txt', 'w') as f:
    #     for r in result:
    #         f.write(str(r))
    #         f.write('\n')
