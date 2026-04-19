from datetime import datetime
import numpy as np


def timestamp():

    return datetime.now().strftime('%Y%m%d%H%M%S')


def build_parent_map(nodes, edges):

    node_set = set(nodes)

    for e in edges:
        if len(e) != 2:
            raise ValueError('Invalid edge format %s: must contain exactly 2 elements (parent, child).' % e)
        if e[0] not in node_set or e[1] not in node_set:
            raise ValueError('Edge %s contains unknown node(s). All nodes must be in the provided node list.' % e)
        if e[0] == e[1]:
            raise ValueError('Self-loop detected in edge %s: parent and child cannot be the same node.' % e)

    parent_map = {node: list() for node in nodes}

    for parent, child in edges:
        parent_map[child].append(parent)

    return parent_map
