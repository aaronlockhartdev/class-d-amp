"""Small, labelled-port RC graphs and their loaded LC state equations."""
from itertools import combinations

import numpy as np

# Fixed nodes: comparator sense, output terminal, ground. Others are anonymous.
SENSE, OUT, GND = range(3)


def networks():
    for nr in (2, 3, 4):
        for nc in (1, 2):
            for n in range(3, 6):
                edges = list(combinations(range(n), 2))
                edges.remove((OUT, GND))
                for r in combinations(edges, nr):
                    for c in combinations(edges, nc):
                        if admissible(n, r, c):
                            yield r, c


def admissible(n, r, c):
    if n == 5:
        def swap(edges):
            return tuple(sorted(tuple(sorted(7-i if i > GND else i for i in e)) for e in edges))
        if (swap(r), swap(c)) < (r, c):
            return False
    adj = [[] for _ in range(n)]
    for k, (i, j) in enumerate(r+c):
        adj[i].append((k, j))
        adj[j].append((k, i))
    for node in adj[3:]:
        types = [k < len(r) for k, _ in node]
        if len(node) < 2 or (len(node) == 2 and len(set(types)) == 1):
            return False
    used, dc = set(), set()

    def visit(i, seen, path):
        if i in (OUT, GND):
            used.update(path)
            if max(path) < len(r):
                dc.add(i)
            return
        for k, j in adj[i]:
            if j not in seen:
                visit(j, seen | {j}, path + [k])

    visit(SENSE, {SENSE}, [])
    if len(dc) != 2 or len(used) != len(r+c):
        return False
    reached = {SENSE}
    for _ in range(n):
        for i, j in r:
            if i in reached or j in reached:
                reached.update((i, j))
    return len(reached) == n


def sample(graph, u, physical):
    """Rows of ohms and farads. Keep all draws in the same component box."""
    nr = len(graph[0])
    if not physical:
        return 10**(3+2*u[:, :nr]), 10**(-11+2*u[:, nr:])
    # Log ratios to R0, then choose a common impedance in the remaining interval.
    ratios = 2*u[:, :nr]-1
    ratios[:, 0] = 0
    low, high = 3-ratios.min(axis=1), 5-ratios.max(axis=1)
    log_r = ratios + (low + (high-low)*u[:, 0])[:, None]
    # Time constants referred to the geometric mean resistance, within a
    # decade of 1 / omega. Intersect with the physical capacitor bounds.
    center = -np.log10(2*np.pi*500e3) - log_r.mean(axis=1, keepdims=True)
    lo, hi = np.maximum(-11, center-1), np.minimum(-9, center+1)
    return 10**log_r, 10**(lo + (hi-lo)*u[:, nr:])


def plant(graph, values, load):
    """Batch of bridge -> [sense, terminal] systems, in seconds. Includes divider loading."""
    r, c = graph
    ohm, farad = values
    n = 1+max(max(e) for e in r+c)
    nodes = np.delete(np.eye(n), GND, axis=1)
    g = np.array([nodes[i]-nodes[j] for i, j in r])
    b = np.array([nodes[i]-nodes[j] for i, j in c] + [nodes[OUT]])
    # Split dynamic and algebraic node voltages by the capacitor incidence rank.
    q = np.linalg.svd(b)[2].T
    k = np.linalg.matrix_rank(b)
    g, b = g @ q, b @ q[:, :k]
    conductance = g.T @ (g / ohm[:, :, None]) + np.outer(q[OUT], q[OUT])/load
    caps = np.column_stack((farad, np.full(len(ohm), 680e-9)))
    storage = b.T @ (b * caps[:, :, None])
    # KCL: C v' = -G v + e_out i. Last state is the inductor current.
    rhs = np.concatenate((-conductance[:, :, :k], np.broadcast_to(q[OUT, :, None],
                          (len(ohm), n-1, 1))), axis=2)
    transform = np.broadcast_to(np.eye(n-1, k+1), rhs.shape).copy()
    if k < n-1:
        transform[:, k:] = np.linalg.solve(conductance[:, k:, k:], rhs[:, k:])
        rhs[:, :k] -= conductance[:, :k, k:] @ transform[:, k:]
    observe = q[:2] @ transform
    a = np.empty((len(ohm), k+1, k+1))
    a[:, :k] = np.linalg.solve(storage, rhs[:, :k])
    a[:, k] = -observe[:, OUT]/30e-6
    a[:, k, k] -= .03/30e-6
    drive = np.zeros((len(ohm), k+1))
    drive[:, k] = 1/30e-6
    return a, drive, observe
