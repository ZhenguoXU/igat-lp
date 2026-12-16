"""Read only the integer adjacency in a trusted local Planetoid graph file."""

import pickle
from collections import defaultdict


class _AdjacencyReader(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("collections", "defaultdict"):
            return defaultdict
        if module in {"__builtin__", "builtins"} and name == "list":
            return list
        raise ValueError("Not an integer adjacency table")


def graph_edges(path):
    with path.open("rb") as stream:
        graph = _AdjacencyReader(stream).load()
    if type(graph) not in (dict, defaultdict) or not all(
        type(k) is int and type(v) is list and all(type(j) is int for j in v)
        for k, v in graph.items()
    ):
        raise ValueError("Expected integer IDs and lists of neighboring IDs")
    return sorted({tuple(sorted((u, v))) for u, vs in graph.items() for v in vs if u != v})
