from configparser import ConfigParser
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import argparse
import joblib
import pandas as pd
import random

from utils import *


def parse_args():
    
    dataset_choices = ['banknote', 'diabetes', 'ionosphere']

    parser = argparse.ArgumentParser(description='Dataset configuration')

    parser.add_argument('dataset', type=str, choices=dataset_choices,
                        help='dataset to use. Must be one of: {%s}' % ', '.join(dataset_choices))
    parser.add_argument('--test_size', type=float, default=0.1,
                        help='proportion of the dataset to include in the test split (default: 0.1)')
    parser.add_argument('--random_state', type=int, default=None,
                        help='random seed for reproducibility (default: None, randomly generated)')

    args = parser.parse_args()

    if args.random_state is None:
        args.random_state = random.randint(0, 2 ** 32 - 1)
        print('[INFO] No random_state provided. Generated seed: %d' % args.random_state)

    return args


if __name__ == '__main__':
 
    args = parse_args()
    
    dataset_dir =  Path('datasets')
    timestamp = timestamp()

    if args.dataset == 'banknote':
        target = 'class'
        file_name = 'BankNote_Authentication.csv'
    elif args.dataset == 'diabetes':
        target = 'Outcome'
        file_name = 'diabetes.csv'
    elif args.dataset == 'ionosphere':
        target = 'class'
        file_name = 'ionosphere.csv'
    else:
        raise ValueError

    if args.dataset == 'ionosphere':
        columns = ['prop_%d' % i for i in range(34)] + [target]
        df = pd.read_csv(dataset_dir / file_name,
                         names=columns,
                         header=None)
        df.drop(columns=columns[:2], inplace=True)
        df[target] = df[target].map({'g': 1,'b': 0})
    else:
        df = pd.read_csv(dataset_dir / file_name)
    
    train_df, test_df = train_test_split(df,
                                         test_size=args.test_size,
                                         stratify=df[target],
                                         random_state=args.random_state)

    X_train = train_df.drop(columns=[target])
    X_test = test_df.drop(columns=[target])
    nodes = X_train.columns.tolist()
    
    scaler = StandardScaler().fit(X_train)
    train_scaled_df = pd.DataFrame(scaler.transform(X_train), columns=nodes)
    train_scaled_df[target] = train_df[target].values
    test_scaled_df = pd.DataFrame(scaler.transform(X_test), columns=nodes)
    test_scaled_df[target] = test_df[target].values

    print(train_scaled_df)
    print(test_scaled_df)
    
    out_dir = Path('splits') / ('%s_%s' % (args.dataset, timestamp))
    out_dir.mkdir(parents=True, exist_ok=True)

    train_scaled_df.to_csv(out_dir / 'train.csv', index=False)
    test_scaled_df.to_csv(out_dir / 'test.csv', index=False)
    joblib.dump(scaler, out_dir / 'scaler.pkl')

    with open(out_dir / 'meta.ini', 'w') as f:

        config = ConfigParser()
        config['dataset'] = {'target': target,
                             'test_size': args.test_size,
                             'random_state': args.random_state}
        config.write(f)
