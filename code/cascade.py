"""
python port of the cascade algorithm (Kim, Ashlock & Yoon 2019, BMC Bioinformatics)

original matlab: github.com/sybirg/cascade

what the matlab does (cascade(A0, facet_node)):
  1. remove all out-going arcs of the facet node (zero its row)
  2. nodes that had >= 1 in-coming arc before and have none now are 'blocked'
  3. add blocked nodes to the affected set, then recurse on each blocked node (in ascending
     order), passing along the matrix that has already been modified by earlier recursion
  the affected set is the cascade set; its size is the cascade number

notes:
  - a node is blocked only when it loses ALL of its in-coming arcs. a cycle keeps itself alive
    (e.g. 6 <-> 7 in the toy network), which is different from losing reachability from sources
  - the facet node itself can end up in its own cascade set if it sits in a cycle and its only
    remaining inputs come from nodes that were blocked
  - nodes are 0-indexed here (matlab is 1-indexed); A[i, j] = 1 means arc i -> j (row = source)

two implementations are provided so they can be tested against each other:
  cascade_reference : line-by-line transcription of cascade.m (slow, copies the matrix)
  cascade_set / cascade_sets : same behavior, but tracks in-degrees instead of recomputing them
"""
import numpy as np


def in_degrees(A):
    """in-degree of each node (column sums of the binarized matrix), as in in_degrees.m"""
    return (np.asarray(A) != 0).sum(axis=0)


def cascade_reference(A0, facet_node, affected_nodes=None):
    """
    python translation of cascade.m, returns (affected_nodes, A1)

    affected_nodes and the A1 output are only used for the recursion, like in the matlab
    """
    A0 = np.asarray(A0)
    if affected_nodes is None:
        affected_nodes = np.array([], dtype=int)
    A1 = A0.copy()

    # in-degree of the input graph
    indeg_prev = in_degrees(A0) > 0

    # remove out-flow connections of the facet node
    A1[facet_node, :] = 0

    # in-degree after removing the facet node's out-flow
    indeg = in_degrees(A1) > 0

    # nodes whose in-degree went from > 0 to 0 (find(indeg_prev - indeg) in matlab)
    blocked_nodes = np.flatnonzero(indeg_prev.astype(int) - indeg.astype(int))
    affected_nodes = np.unique(np.concatenate([affected_nodes, blocked_nodes])).astype(int)

    # recurse on each blocked node using the already-modified matrix
    for node_i in blocked_nodes:
        affected_nodes, A1 = cascade_reference(A1, node_i, affected_nodes)
    return affected_nodes, A1


def _out_neighbors(A):
    """sorted array of out-neighbors for every node"""
    A = np.asarray(A)
    return [np.flatnonzero(A[i]) for i in range(A.shape[0])]


def _cascade_from(facet_node, out_nbrs, indeg0):
    """
    cascade set of one node from precomputed out-neighbors and in-degrees

    same order of operations as the recursive matlab, but with an explicit stack (no recursion
    limit) and a running in-degree vector instead of recomputing in_degrees on a matrix copy
    """
    indeg = indeg0.copy()
    zeroed = np.zeros(len(indeg0), dtype=bool) # rows (out-arcs) already removed
    affected = set()

    stack = [iter([facet_node])]
    while stack:
        try:
            node = next(stack[-1])
        except StopIteration:
            stack.pop()
            continue
        if zeroed[node]: # row already empty, matlab call finds nothing blocked
            continue
        zeroed[node] = True
        nbrs = out_nbrs[node]
        if len(nbrs) == 0:
            continue
        indeg[nbrs] -= 1
        blocked = nbrs[indeg[nbrs] == 0] # had an arc from this node, so count was > 0 before
        affected.update(blocked.tolist())
        stack.append(iter(blocked)) # children are fully processed (depth first) in ascending order
    return np.array(sorted(affected), dtype=int)


def cascade_set(A, facet_node):
    """cascade set (sorted node indices) of a single node"""
    return _cascade_from(facet_node, _out_neighbors(A), in_degrees(A))


def cascade_sets(A):
    """cascade set of every node, list of arrays indexed by node"""
    out_nbrs = _out_neighbors(A)
    indeg0 = in_degrees(A)
    return [_cascade_from(i, out_nbrs, indeg0) for i in range(len(indeg0))]


def cascade_numbers(sets):
    """cascade number (size of cascade set) of every node, from the output of cascade_sets"""
    return np.array([len(s) for s in sets], dtype=int)


def leading_cascade_nodes(sets):
    """
    boolean array, True if a node is not a member of any OTHER node's cascade set

    paper definition: a cascade set is independent if its members are not included in any other
    cascade set, and the node generating it is a 'leading cascade node'. zero-cascade nodes that
    are not in anyone else's set count too (E. coli: 697 of the 894 leading reactions have c = 0)
    """
    included = np.zeros(len(sets), dtype=bool)
    for i, s in enumerate(sets):
        members = s[s != i] # a node in its own set does not count as included in 'another' set
        included[members] = True
    return ~included
