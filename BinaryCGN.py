from collections import defaultdict
from itertools import combinations
from scipy.special import expit
from scipy.stats import multivariate_normal, truncnorm
import json
import math
import networkx as nx
import numpy as np
import pandas as pd
import random

from utils import *


class BinaryCGN:

    classifs = [0, 1]

    def __init__(self, parameters, target='Y', prior_1=0.5):

        self._struct_graph = nx.DiGraph()

        for i, (node, attrs) in enumerate(parameters.items()):
            
            self._struct_graph.add_node(node,
                             index=i,
                             intercept=attrs['intercept'],
                             std_dev=attrs['std_dev'])

            if 'coefficient' in attrs:
                for parent, coeff_list in attrs['coefficient'].items():
                    self._struct_graph.add_edge(parent, node)
                    self._struct_graph.edges[parent, node]['coefficient'] = coeff_list

        if not nx.is_directed_acyclic_graph(self._struct_graph):
            raise ValueError('Graph is not a DAG.')

        self._target = str(target)
        self._prior_1 = float(prior_1)


    @classmethod
    def from_random(cls, num_nodes, struct_type='BAN', num_edges=-1, random_state=42):

        rand = random.Random(random_state)
        nodes = ['X%d' % (i + 1) for i in range(num_nodes)]
        edges = list()

        if struct_type == 'BAN':

            max_edges = num_nodes * (num_nodes - 1) / 2

            if num_edges > max_edges:
                raise ValueError('The number of edges (%d) exceeds the maximum number of possible edges (%d).' % (num_edges, max_edges))

            edges = rand.sample(list(combinations(nodes, 2)), num_edges)

        elif struct_type == 'TAN':

            shuffled_nodes = nodes.copy()
            connected = [shuffled_nodes.pop(0)]

            while shuffled_nodes:

                a = rand.choice(connected)
                b = shuffled_nodes.pop(rand.randrange(len(shuffled_nodes)))
                edges.append((a, b))
                connected.append(b)

        parent_map = build_parent_map(nodes, edges)
        parameters = {node: {'intercept': [],
                             'std_dev': [],
                             **({'coefficient': defaultdict(list)} if parent_map[node] else {})}
                      for node in nodes}

        for c in [0, 1]:
            for node in nodes:
                if parent_map[node]:
                    for par in parent_map[node]:
                        parameters[node]['coefficient'][par].append(rand.uniform(-0.8, 0.8))
                    parameters[node]['intercept'].append(rand.uniform(-1.5, 1.5))
                    parameters[node]['std_dev'].append(rand.uniform(0.3, 0.8))
                else:
                    parameters[node]['intercept'].append(rand.uniform(-2.0, 2.0))
                    parameters[node]['std_dev'].append(rand.uniform(0.5, 1.0))

        return cls(parameters, target='Y', prior_1=rand.betavariate(10, 10))


    @property
    def nodes(self):

        return sorted(self._struct_graph.nodes, key=self.index_of)


    @property
    def edges(self):

        return list(self._struct_graph.edges)


    @property
    def target(self):

        return self._target


    def par_nodes(self, node):

        return sorted(self._struct_graph.predecessors(node), key=self.index_of)


    def index_of(self, node):

        return self._struct_graph.nodes[node]['index']


    def predict(self, x):

        log_liks = [None, None]

        for c in BinaryCGN.classifs:

            joint_mean, joint_cov = self.to_joint_gaussian(c)
            log_liks[c] = math.log(self.prior_prob(c)) + multivariate_normal.logpdf(x, mean=joint_mean, cov=joint_cov)
        
        return expit(log_liks[1] - log_liks[0])


    def simulate(self, num, random_state=None):

        rng = np.random.default_rng(seed=random_state)
        df_all = list()

        for c in BinaryCGN.classifs:

            num_cls = round(num * self.prior_prob(c))
            joint_mean, joint_cov = self.to_joint_gaussian(c)

            samples = rng.multivariate_normal(mean=joint_mean, cov=joint_cov, size=num_cls)
            df = pd.DataFrame(samples, columns=self.nodes)
            df[self._target] = c

            df_all.append(df)

        return pd.concat(df_all, ignore_index=True)


    def prior_prob(self, c):

        if c in BinaryCGN.classifs:
            return c * self._prior_1 + (1 - c) * (1 - self._prior_1)
        else:
            raise ValueError


    def weight(self, node, parent, c):

        return self._struct_graph.edges[(parent, node)]['coefficient'][c]


    def bias(self, node, c):

        return self._struct_graph.nodes[node]['intercept'][c]
        

    def std(self, node, c):

        return self._struct_graph.nodes[node]['std_dev'][c]


    def to_joint_gaussian(self, c):

        joint_mean = np.zeros((len(self)))
        dev_weights = np.identity(len(self))
        variances = np.zeros((len(self)))

        for node in nx.topological_sort(self._struct_graph):
            
            i = self.index_of(node)
            mean = self.bias(node, c)
            
            for par in self.par_nodes(node):
                
                j = self.index_of(par)
                weight = self.weight(node, par, c)
                mean += weight * joint_mean[j]
                dev_weights[i, j] -= weight
            
            joint_mean[i] = mean
            variances[i] = self.std(node, c) ** 2
       
        joint_cov = np.linalg.inv(dev_weights) @ np.diag(variances) @ np.linalg.inv(dev_weights).T
        
        return joint_mean, joint_cov


    def __len__(self):

        return len(self.nodes)


    def __repr__(self):

        s = list()

        for c in BinaryCGN.classifs:

            s.append('Class: %d' % c)
            
            for node in self.nodes:

                par_nodes = self.par_nodes(node)
                dep, ww = '', ''

                if par_nodes:
                    dep = ' | %s' % ', '.join(par_nodes)
                    ww = ' + %s' % ' + '.join(['%.4f*%s' % (self.weight(node, par, c), par) for par in par_nodes])

                ss = 'P(%s%s) = N(%.4f%s; %.4f**2)' % (node, dep,
                                                       self.bias(node, c), ww,
                                                       self.std(node, c))
                s.append(ss)

        return '\n'.join(s)


if __name__ == '__main__':

    num_nodes = 2
    random_state = 42

    cgn = BinaryCGN.from_random(num_nodes, struct_type='TAN', num_edges=50, random_state=random_state)
    print(cgn)

    joint_mean, joint_cov = cgn.to_joint_gaussian(0)
    whitening = np.linalg.cholesky(np.linalg.inv(joint_cov))

    x = joint_mean
    print('prediction:', cgn.predict(x))
    print(cgn.simulate(100, random_state=random_state))

    x = [[0, 0], [1, 1], joint_mean]
    print('prediction:', cgn.predict(x))
    
    # print(gbc.predict([0.7, 0.1, -0.1, 0.2, 0.5]))
    # gbc.export('model_config/test.json')

    '''
    pos = nx.spring_layout(dag)
    nx.draw(dag, pos, with_labels=True, arrows=True, node_color='lightblue', edge_color='gray')
    plt.title("Random DAG")
    plt.show()
    '''
