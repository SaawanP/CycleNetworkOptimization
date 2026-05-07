"""
cyclopt_env.py

Minimal Cyclopt environment for Connor's GNN REINFORCE training.


--------------------
Usage Instructions
----------------------

#---------------------------------
#    Call Part 1: Data Preparation
#---------------------------------

# Code
# Call once 

from cyclopt_env import init_cyclopt_graph

# selected_rows, filtered_flows, target_node already built from your CSV/Excel

cy = init_cyclopt_graph(
            selected_rows=selected_rows,
            filtered_flows=filtered_flows,
            target_node=1072,
            w=np.array([0.7, 0.2, 0.1]),  # or another preference vector
        )

# Build edge_index aligned with our internal edge order

edge_index, node_to_idx = cy.to_edge_index()

#cy.edges is a Python list of edges: [(u0,v0), (u1,v1), ..., (uE-1, vE-1)].
#edge_index is a PyTorch tensor of shape [2, E] where
#edge_index[:, k] = (idx(u_k), idx(v_k)) in the same order as cy.edges.

#This builds the full triangulated network, pre-computes flows/costs,
#and sets F/T/C normalization bounds from simple heuristics.

   

#---------------------------------
#     Call Part 2: Connor's Training Loop
#--------------------------------

from cyclopt_env import cost_function

def rl_train_step(model, optimizer, data):
    model.train()
    data = data.to(device)

    logits = model(data.x, data.edge_index)
    distribution = torch.distributions.Bernoulli(logits=logits)

    action = distribution.sample()
    log_prob = distribution.log_prob(action).sum()

    reward = cost_function(data, action)
    reward = torch.tensor(reward, dtype=torch.float, device=device)

    loss = -log_prob * reward

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    return loss.item(), reward.item()
#-------------------------


#---------------------------
Dependencies
------------
- numpy
- pandas
- networkx
- geopy
- scikit-learn
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple, List, Set, Optional

import copy
import numpy as np
import pandas as pd
import networkx as nx

from collections import defaultdict
from geopy.distance import geodesic
from sklearn.metrics import pairwise_distances
from math import radians, sin, cos, sqrt, atan2

import torch


# ---------------------------------------------------------------------
# 1. Low-level helpers: distances & base graph construction
# ---------------------------------------------------------------------

AVG_BIKE_SPEED = 19.47306   # km/h
COST_PER_KM    = 1_223_000  # $/km

TARGET_NODE = 1072  # University of Toronto

def haversine_distance(coord1, coord2) -> float:
    """Great-circle distance between two (lat, lon) points in km."""
    lat1, lon1 = map(radians, coord1)
    lat2, lon2 = map(radians, coord2)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat / 2)**2 + cos(lat1) * cos(lat2) * sin(dlon / 2)**2
    c = 2 * atan2(sqrt(a), sqrt(1 - a))
    return 6373 * c


def networkx_installization(selected_rows: pd.DataFrame,
                            flows: pd.DataFrame,
                            edges: List[Tuple[int, int]]) -> nx.Graph:
    """
    Build the base NetworkX graph with attributes:

        node: 'pos'  = (lat, lon)
        edge: 'distance' (km), 'flow' (aggregated OD flows)

    This is a direct extraction of your original function.
    """
    # Node attributes
    node_attributes = {
        row['name']: {'pos': (row['lat'], row['lon'])}
        for _, row in selected_rows.iterrows()
    }

    G = nx.Graph()
    for node, attr in node_attributes.items():
        G.add_node(node, **attr)

    # Add edges with distance and initial flow=0
    for u, v in edges:
        lat1, lon1 = node_attributes[u]['pos']
        lat2, lon2 = node_attributes[v]['pos']
        distance = geodesic((lat1, lon1), (lat2, lon2)).kilometers
        G.add_edge(u, v, distance=distance, flow=0)

    # Group flows by target node (dest)
    flows_by_target = defaultdict(list)
    for _, row in flows.iterrows():
        flows_by_target[row['dest']].append((row['origin'], row['count']))

    # Accumulate flow along shortest paths for each target
    for target, fls in flows_by_target.items():
        edge_flow_accumulator = defaultdict(int)
        for origin, flow_value in fls:
            if origin == target or origin not in G or target not in G:
                continue
            try:
                path = nx.shortest_path(G, source=origin, target=target,
                                        weight='distance')
            except nx.NetworkXNoPath:
                continue
            for i in range(len(path) - 1):
                u, v = path[i], path[i + 1]
                edge = tuple(sorted((u, v)))
                edge_flow_accumulator[edge] += flow_value

        for (u, v), flow in edge_flow_accumulator.items():
            G[u][v]['flow'] += flow

    return G


# ---------------------------------------------------------------------
# 2. Heuristic edge sets (for initial graph + bounds)
# ---------------------------------------------------------------------

def triangulation_heuristic(selected_rows: pd.DataFrame) -> List[Tuple[int, int]]:
    """Delaunay triangulation over nodes → list of (node_id, node_id) edges."""
    points = np.array([
        [row['lat'], row['lon']] for _, row in selected_rows.iterrows()
    ])
    tri = nx.utils.geometric.delaunay_triangles(points)

    # tri is generator of 3-point triangles; replicate your logic:
    edges: Set[Tuple[int, int]] = set()
    idx_to_name = {
        idx: row['name'] for idx, (_, row)
        in enumerate(selected_rows.reset_index().iterrows())
    }

    for simplex in tri:
        # simplex is sequence of point indices
        s = list(simplex)
        for (i, j) in [(0, 1), (1, 2), (2, 0)]:
            a, b = idx_to_name[s[i]], idx_to_name[s[j]]
            edge = tuple(sorted((a, b)))
            edges.add(edge)

    return list(edges)


def mst_heuristic(selected_rows: pd.DataFrame) -> List[Tuple[int, int]]:
    """MST over triangulation edges using haversine distance as weight."""
    coord_lookup = selected_rows.set_index('name')[['lat', 'lon']].to_dict('index')
    tri_edges = triangulation_heuristic(selected_rows)

    G = nx.Graph()
    for a, b in tri_edges:
        if a in coord_lookup and b in coord_lookup:
            dist = haversine_distance(
                list(coord_lookup[a].values()),
                list(coord_lookup[b].values())
            )
            G.add_edge(a, b, weight=dist)

    mst = nx.minimum_spanning_tree(G)
    return list(mst.edges())


def hub_and_spoke_heuristic(selected_rows: pd.DataFrame,
                            hub_node: int) -> List[Tuple[int, int]]:
    """Connect every non-hub node directly to hub_node."""
    not_hub_nodes = selected_rows[selected_rows['name'] != hub_node]
    return [(int(row['name']), int(hub_node)) for _, row in not_hub_nodes.iterrows()]


def tree_heuristic(selected_rows: pd.DataFrame,
                   n: int,
                   hub_node: int) -> List[Tuple[int, int]]:
    """Breadth-first geometric tree with at most n children per node."""
    hub_df = selected_rows[selected_rows['name'] == hub_node]
    rest_df = selected_rows[selected_rows['name'] != hub_node]
    all_nodes = pd.concat([hub_df, rest_df])

    all_nodes['lat_rad'] = all_nodes['lat'].apply(radians)
    all_nodes['lon_rad'] = all_nodes['lon'].apply(radians)
    coords_rad = all_nodes[['lat_rad', 'lon_rad']].to_numpy()

    dist_mtx = pd.DataFrame(
        pairwise_distances(coords_rad, metric='haversine') * 6373,
        index=all_nodes['name'],
        columns=all_nodes['name'],
    )

    edges: List[Tuple[int, int]] = []
    visited: Set[int] = {hub_node}
    queue: List[int] = [hub_node]

    while queue:
        current = queue.pop(0)
        if current not in dist_mtx.index:
            continue
        neighbors = (
            dist_mtx.loc[current]
            .drop(index=list(visited), errors='ignore')
            .sort_values()
            .head(n)
            .index.tolist()
        )
        for nb in neighbors:
            nb = int(nb)
            edges.append((nb, current))
            if nb not in visited:
                visited.add(nb)
                queue.append(nb)

    return edges


def tree_knitting(selected_rows: pd.DataFrame,
                  hub_node: int,
                  threshold: float = 1.1) -> List[Tuple[int, int]]:
    """
    Simplified version: connect each node to hub via a greedy mid-point
    search. For Connor's purposes, we only need another "shape" of
    baseline network to make F/T/C bounds less brittle.
    """
    def find_middle_node(start, end) -> Optional[int]:
        try:
            coord_start = selected_rows.loc[
                selected_rows['name'] == start, ['lat', 'lon']
            ].iloc[0].tolist()
            coord_end = selected_rows.loc[
                selected_rows['name'] == end, ['lat', 'lon']
            ].iloc[0].tolist()
        except IndexError:
            return None

        mid_lat = (coord_start[0] + coord_end[0]) / 2
        mid_lon = (coord_start[1] + coord_end[1]) / 2
        midpoint = [mid_lat, mid_lon]

        se_dist = haversine_distance(coord_start, coord_end)
        se_dist_thres = se_dist * threshold

        candidates = selected_rows[
            ~selected_rows['name'].isin([start, end])
        ].copy()
        candidates['mid_dist'] = candidates.apply(
            lambda row: haversine_distance([row['lat'], row['lon']], midpoint),
            axis=1
        )
        candidates = candidates.sort_values('mid_dist')

        for _, row in candidates.iterrows():
            middle = int(row['name'])
            coord_mid = [row['lat'], row['lon']]
            sm_dist = haversine_distance(coord_start, coord_mid)
            me_dist = haversine_distance(coord_mid, coord_end)
            if sm_dist + me_dist <= se_dist_thres:
                return middle
        return None

    def recursive_path(start, end) -> List[int]:
        middle = find_middle_node(start, end)
        if middle is None:
            return [start, end]
        p1 = recursive_path(start, middle)
        p2 = recursive_path(middle, end)
        return p1[:-1] + p2

    def path_to_edges(path: List[int]) -> List[Tuple[int, int]]:
        return list(zip(path[:-1], path[1:]))

    all_edges: List[List[Tuple[int, int]]] = []
    for _, row in selected_rows[selected_rows['name'] != hub_node].iterrows():
        start = int(row['name'])
        path = recursive_path(start, hub_node)
        all_edges.append(path_to_edges(path))

    # flatten & deduplicate
    seen: Set[Tuple[int, int]] = set()
    cleaned: List[Tuple[int, int]] = []
    for group in all_edges:
        for a, b in group:
            key = tuple(sorted((a, b)))
            if key not in seen:
                seen.add(key)
                cleaned.append((a, b))
    return cleaned


# ---------------------------------------------------------------------
# 3. Objective metrics F, T, C and scalarization J_obj
# ---------------------------------------------------------------------

def compute_total_flow(G: nx.Graph) -> float:
    """Total edge flow in a subgraph."""
    return float(sum(data.get('flow', 0.0) for _, _, data in G.edges(data=True)))


def compute_avg_time(G: nx.Graph, target_node: int = TARGET_NODE) -> float:
    """
    Average commute time (hours) to `target_node`, weighted by edge flows.
    This mirrors your original `compute_avg_time` function.
    """
    if target_node not in G:
        return float('inf')

    shortest_paths = nx.single_source_dijkstra_path_length(
        G, target_node, weight='distance'
    )

    total_time = 0.0
    total_flow = 0.0

    for node, time_to_university in shortest_paths.items():
        for _, edge_data in G[node].items():
            flow = edge_data.get('flow', 0.0)
            total_time += (time_to_university / AVG_BIKE_SPEED) * flow
            total_flow += flow

    if total_flow == 0:
        return float('inf')

    return float(total_time / total_flow)


def compute_total_cost(G: nx.Graph) -> float:
    """Total construction cost (distance × COST_PER_KM)."""
    return float(
        sum(data.get('distance', 0.0) * COST_PER_KM
            for _, _, data in G.edges(data=True))
    )


def _normalize_Z(Z: float, Z_min: float, Z_max: float) -> float:
    """
    Normalize scalar Z into [0,1] using affine scaling and clipping.
    """
    if Z_max <= Z_min:
        return 0.0
    z_tilde = (Z - Z_min) / (Z_max - Z_min)
    return float(np.clip(z_tilde, 0.0, 1.0))


def compute_J_obj(F: float, T: float, C: float,
                  w: np.ndarray,
                  F_min: float, F_max: float,
                  T_min: float, T_max: float,
                  C_min: float, C_max: float) -> float:
    """
    J_obj(G; w) = w_F * F̃(G) - w_T * T̃(G) - w_C * C̃(G),
    where each metric is normalized to [0,1].
    """
    w = np.asarray(w, dtype=float)
    assert w.shape[0] == 3, "w must be (w_F, w_T, w_C)"

    F_tilde = _normalize_Z(F, F_min, F_max)
    T_tilde = _normalize_Z(T, T_min, T_max)
    C_tilde = _normalize_Z(C, C_min, C_max)

    w_F, w_T, w_C = w
    J = w_F * F_tilde - w_T * T_tilde - w_C * C_tilde
    return float(J)


# ---------------------------------------------------------------------
# 4. Bounds via simple heuristics
# ---------------------------------------------------------------------

def compute_FTC_bounds_from_heuristics(selected_rows: pd.DataFrame,
                                       filtered_flows: pd.DataFrame,
                                       target_node: int) -> Dict[str, float]:
    """
    Build several heuristic networks and take min/max of F, T, C across them.
    This is a simplified version of your big dataframe code.
    """
    heuristics = [
        triangulation_heuristic(selected_rows),
        mst_heuristic(selected_rows),
        hub_and_spoke_heuristic(selected_rows, target_node),
        tree_heuristic(selected_rows, 5, target_node),
        tree_knitting(selected_rows, target_node),
    ]

    F_vals: List[float] = []
    T_vals: List[float] = []
    C_vals: List[float] = []

    for edges in heuristics:
        G = networkx_installization(selected_rows, filtered_flows, edges)
        F_vals.append(compute_total_flow(G))
        T_vals.append(compute_avg_time(G, target_node=target_node))
        C_vals.append(compute_total_cost(G))

    bounds = {
        "F_min": float(min(F_vals)),
        "F_max": float(max(F_vals)),
        "T_min": float(min(T_vals)),
        "T_max": float(max(T_vals)),
        "C_min": float(min(C_vals)),
        "C_max": float(max(C_vals)),
    }
    return bounds


# ---------------------------------------------------------------------
# 5. Lightweight adapter for Connor's GNN
# ---------------------------------------------------------------------

@dataclass
class CycloptGraphForGNN:
    """
    Holds the full triangulated graph + metadata for cost_function.

    Attributes
    ----------
    base_graph : nx.Graph
        Graph with all candidate edges and precomputed flows.
    edges      : List[(u,v)]
        Fixed ordering over edges. Connor's action[k] corresponds to edges[k].
    w          : np.ndarray, shape (3,)
        Preference weights (w_F, w_T, w_C).
    target_node : int
        Hub node (University of Waterloo / change to our requirement).
    bounds     : dict
        Keys: F_min, F_max, T_min, T_max, C_min, C_max.
    """
    base_graph: nx.Graph
    edges: List[Tuple[int, int]]
    w: np.ndarray
    target_node: int
    bounds: Dict[str, float]

    def evaluate_action_vector(self, action) -> Tuple[float, float, float, float]:
        """
        Given an action vector over edges (0 = remove, 1 = keep), construct the
        pruned graph and return (J, F, T, C).
        """
        # Convert action → 1D numpy array of ints
        if torch is not None and isinstance(action, torch.Tensor):
            a = action.detach().cpu().numpy().astype(int).reshape(-1)
        else:
            a = np.asarray(action, dtype=int).reshape(-1)

        if a.shape[0] != len(self.edges):
            raise ValueError(
                f"Action length {a.shape[0]} != number of edges {len(self.edges)}. "
                "Connor must ensure edge_index uses the same edge order."
            )

        # Keep edges with action==1
        active_edges = [e for e, flag in zip(self.edges, a) if flag == 1]

        if len(active_edges) == 0:
            # Completely empty network – give very bad reward
            return -1e9, 0.0, float('inf'), 0.0

        # Build active subgraph
        G_active = self.base_graph.edge_subgraph(active_edges).copy()

        # Compute raw metrics
        F = compute_total_flow(G_active)
        T = compute_avg_time(G_active, target_node=self.target_node)
        C = compute_total_cost(G_active)

        # Scalarized objective
        b = self.bounds
        J = compute_J_obj(
            F, T, C,
            self.w,
            b["F_min"], b["F_max"],
            b["T_min"], b["T_max"],
            b["C_min"], b["C_max"],
        )
        return J, F, T, C

    # Optional helper so Connor can build Data with matching edge order
    def to_edge_index(self):
        """
        Returns:
            edge_index : torch.LongTensor of shape [2, E]
            node_to_idx: dict mapping node_id -> row index (0..N-1)

        Connor can use this to build PyG Data so that his action vector
        is aligned with `self.edges`.
        """
        if torch is None:
            raise ImportError("torch is required for to_edge_index().")

        nodes = sorted(self.base_graph.nodes())
        node_to_idx = {node: i for i, node in enumerate(nodes)}
        src = [node_to_idx[u] for (u, _) in self.edges]
        dst = [node_to_idx[v] for (_, v) in self.edges]
        edge_index = torch.tensor([src, dst], dtype=torch.long)
        return edge_index, node_to_idx


# Global singleton used by cost_function
_CYGRAPH: Optional[CycloptGraphForGNN] = None


def init_cyclopt_graph(selected_rows: pd.DataFrame,
                       filtered_flows: pd.DataFrame,
                       target_node: int = TARGET_NODE,  # University of Toronto
                       w: np.ndarray | None = None,
                       bounds: Dict[str, float] | None = None,
                       edges: List[Tuple[int, int]] | None = None
                       ) -> CycloptGraphForGNN:
    """
    Initialize global CycloptGraphForGNN (call ONCE before training).

    Parameters
    ----------
    selected_rows : DataFrame
        Node table with columns ['name','lat','lon',...].
    filtered_flows : DataFrame
        OD flows with columns ['origin','dest','count'].
    target_node : int
        Hub node id (default 1072).
    w : array-like of length 3
        Preference vector (w_F, w_T, w_C).
    bounds : dict or None
        Optional precomputed F/T/C bounds. If None, we compute them from
        several heuristic networks.
    edges : list of (u,v) or None
        If None, we use triangulation_heuristic(selected_rows).

    Returns
    -------
    CycloptGraphForGNN instance (also stored globally for cost_function).
    """
    global _CYGRAPH

    if edges is None:
        edges = triangulation_heuristic(selected_rows)

    base_graph = networkx_installization(selected_rows, filtered_flows, edges)

    if bounds is None:
        bounds = compute_FTC_bounds_from_heuristics(
            selected_rows, filtered_flows, target_node
        )

    if w is None:
        w = np.array([0.7, 0.2, 0.1], dtype=float)
    else:
        w = np.asarray(w, dtype=float)

    cy = CycloptGraphForGNN(
        base_graph=base_graph,
        edges=list(edges),
        w=w,
        target_node=target_node,
        bounds=bounds,
    )
    _CYGRAPH = cy
    return cy


def set_preference_vector(w: np.ndarray):
    """
    Convenience function to update global preference vector w.
    """
    global _CYGRAPH
    if _CYGRAPH is None:
        raise RuntimeError("Call init_cyclopt_graph(...) before set_preference_vector().")
    _CYGRAPH.w = np.asarray(w, dtype=float)


def cost_function(data, action) -> float:
    """
    Function Connor plugs into his rl_train_step.

    Parameters
    ----------
    data : torch_geometric.data.Data
        Unused except that its edge count should match len(action).
        (Connor uses data.x and data.edge_index inside his GNN; we only
         care about the action vector length.)
    action : torch.Tensor or array-like, shape (E,)
        Bernoulli sample over edges: 1 = keep edge, 0 = drop edge.

    Returns
    -------
    reward : float
        J_obj(G(action); w) – larger is better.
    """
    if _CYGRAPH is None:
        raise RuntimeError(
            "Cyclopt graph not initialized. Call init_cyclopt_graph(...) once "
            "before using cost_function()."
        )

    J, F, T, C = _CYGRAPH.evaluate_action_vector(action)
    return float(J)



#-------------------------------------------
#         Running for Connor
#-------------------------------------------

# cyclopt_env.py  (at the bottom of the file)

import torch
from torch_geometric.data import Data

# 1) Build your graph + GraphMonitor exactly as in My_RL_code
edges = triangulation_heurstic(selected_rows)
gm = GraphMonitor(
    edges=edges,
    selected_rows=selected_rows,
    filtered_flows=filtered_flows,
    name="triangulated_graph",
)

# 2) Build a deterministic node index mapping and edge_index for PyG
def to_edge_index_from_gm(gm: GraphMonitor):
    """
    Build (edge_index, node_to_idx) from the underlying NetworkX graph in gm.
    """
    G = gm.base_graph
    nodes = sorted(G.nodes())
    node_to_idx = {n: i for i, n in enumerate(nodes)}

    # Use the *full* candidate edge set (E_tri)
    edge_list = []
    for u, v in G.edges():
        i = node_to_idx[u]
        j = node_to_idx[v]
        edge_list.append((i, j))
        edge_list.append((j, i))  # undirected -> bidirectional

    edge_index = torch.tensor(edge_list, dtype=torch.long).t()  # shape [2, E]
    return edge_index, node_to_idx

# 3) Precompute once at import
EDGE_INDEX, NODE_TO_IDX = to_edge_index_from_gm(gm)

def get_edge_index():
    """
    Convenience accessor: returns (edge_index, node_to_idx).
    """
    return EDGE_INDEX, NODE_TO_IDX

def get_pyg_data():
    """
    Build a simple PyG Data object for Connor:
      - x: node features (here we just use identity as a placeholder)
      - edge_index: shared EDGE_INDEX
    Connor can extend/replace x later.
    """
    edge_index, node_to_idx = get_edge_index()
    num_nodes = len(node_to_idx)

    # Simple node features: identity matrix (num_nodes x num_nodes)
    x = torch.eye(num_nodes, dtype=torch.float)

    data = Data(x=x, edge_index=edge_index)
    # You can attach extra attributes if helpful:
    # data.node_to_idx = node_to_idx
    return data, node_to_idx