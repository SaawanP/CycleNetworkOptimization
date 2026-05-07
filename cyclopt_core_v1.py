#!/usr/bin/env python

from __future__ import annotations

# ============
# 0. Imports
# ============

import copy
import json
import random
from dataclasses import dataclass
from typing import Any, Callable, Dict, Hashable, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

import networkx as nx
from collections import defaultdict

from geopy.distance import geodesic
from sklearn.metrics import pairwise_distances
from math import radians, sin, cos, sqrt, atan2

from scipy.spatial import Delaunay

import folium
import matplotlib.pyplot as plt

# PyTorch Geometric (Connor’s format)
import torch
from torch_geometric.data import Data

# Type aliases
Node = Hashable
Edge = Tuple[Node, Node]

# ======================================================
# 1. Data loading from raw_data/cycle_flows.xlsx
# ======================================================

def load_cycle_data(
    data_folder: str = "raw_data/",
    target_node: int = 1072,
):
    """
    Load the Toronto cycling Data (Excel Sheet) for RL environment.

    Returns
    -------
    selected_rows : pd.DataFrame
        Node table restricted to the OD pairs involving target_node.
    filtered_flows : pd.DataFrame
        Symmetrized (origin, dest, count) flows involving target_node.
    target_node : int
        Hub node ID (default 1072).
    target_node_coordinates : list[float]
        [lat, lon] for the target_node.
    """
    location_df = pd.read_excel(data_folder + "cycle_flows.xlsx", sheet_name=1)
    flows_df = pd.read_excel(data_folder + "cycle_flows.xlsx", sheet_name=2)

    # Combine symmetric trips, sum counts
    flows_df["sorted_pair"] = flows_df.apply(
        lambda row: tuple(sorted([row["origin"], row["dest"]])), axis=1
    )
    aggregated_flows = (
        flows_df.groupby("sorted_pair")["count"]
        .sum()
        .reset_index()
    )
    aggregated_flows[["origin", "dest"]] = pd.DataFrame(
        aggregated_flows["sorted_pair"].tolist(),
        index=aggregated_flows.index,
    )
    aggregated_flows = aggregated_flows[["origin", "dest", "count"]]

    filtered_flows = aggregated_flows[
        (aggregated_flows["origin"] == target_node)
        | (aggregated_flows["dest"] == target_node)
    ]

    # Unique nodes in these OD pairs
    unique_nodes = pd.unique(filtered_flows[["origin", "dest"]].values.ravel("K"))

    selected_rows = location_df[location_df["name"].isin(unique_nodes)].copy()
    selected_rows["Latlog"] = (
        "[" + selected_rows["lat"].astype(str) + "," + selected_rows["lon"].astype(str) + "]"
    )

    # Coordinates for target_node
    target_node_id_l = selected_rows.loc[selected_rows["name"] == target_node]
    target_node_id = target_node_id_l.index[0]
    target_node_coordinates = [
        float(selected_rows.loc[target_node_id, "lat"]),
        float(selected_rows.loc[target_node_id, "lon"]),
    ]

    return selected_rows, filtered_flows, target_node, target_node_coordinates


# ======================================================
# 2. Visualization helpers (unchanged from Simha's code)
# ======================================================

def folium_flow_map(graph, selected_rows, center_node: int, zoom: int = 14):
    name_to_coords = {}
    for _, row in selected_rows.iterrows():
        try:
            name = int(row["name"])
            coords = json.loads(row["Latlog"])
            coords = [float(coords[0]), float(coords[1])]
            name_to_coords[name] = coords
        except Exception:
            continue

    graph = nx.relabel_nodes(graph, lambda x: int(x))
    center = name_to_coords.get(center_node, [43.4723, -80.5449])
    m = folium.Map(location=center, zoom_start=zoom)

    # edges with flow
    for u, v, data in graph.edges(data=True):
        if u in name_to_coords and v in name_to_coords:
            flow = data.get("flow", 1)
            weight = max(1, min(float(flow), 10))
            folium.PolyLine(
                locations=[name_to_coords[u], name_to_coords[v]],
                color="green",
                weight=weight,
                opacity=0.7,
                popup=f"{u} → {v}, flow: {flow}",
            ).add_to(m)

    # nodes
    for name, coord in name_to_coords.items():
        color = "red" if name == center_node else "blue"
        folium.CircleMarker(
            location=coord,
            radius=5,
            color=color,
            fill=True,
            fill_color=color,
            popup=f"Node {name}",
        ).add_to(m)

    return m


def folium_map(edges: List[Edge], target_node: int, target_node_coordinates, selected_rows):
    name_to_coords = dict(
        zip(selected_rows["name"], selected_rows["Latlog"].apply(json.loads))
    )
    center = name_to_coords.get(target_node, target_node_coordinates)
    m = folium.Map(location=center, zoom_start=14)

    for name, coord in name_to_coords.items():
        color = "red" if name == target_node else "blue"
        folium.CircleMarker(
            location=coord,
            radius=6,
            color=color,
            fill=True,
            fill_color=color,
            popup=f"Node {name}",
        ).add_to(m)

    for a, b in edges:
        if a in name_to_coords and b in name_to_coords:
            folium.PolyLine(
                locations=[name_to_coords[a], name_to_coords[b]],
                color="gray",
                weight=2,
                opacity=0.6,
            ).add_to(m)

    return m


def map_function(selected_rows, edges: List[Edge], target_node: int):
    selected_rows = selected_rows.copy()
    selected_rows["coords"] = selected_rows["Latlog"].apply(json.loads)

    n = len(selected_rows.index)
    points = np.array(selected_rows["coords"].tolist())

    name_to_coords = dict(zip(selected_rows["name"], selected_rows["coords"]))

    plt.figure(figsize=[10, 10])

    for a, b in edges:
        if a in name_to_coords and b in name_to_coords:
            x_vals = [name_to_coords[a][0], name_to_coords[b][0]]
            y_vals = [name_to_coords[a][1], name_to_coords[b][1]]
            plt.plot(x_vals, y_vals, "b-")

    plt.plot(points[:, 0], points[:, 1], "o", color="green")

    target_node_point = name_to_coords.get(target_node)
    if target_node_point is not None:
        plt.plot(
            target_node_point[0],
            target_node_point[1],
            "ro",
            markersize=12,
            label=f"Target Node {target_node}",
        )

    for name, coord in name_to_coords.items():
        plt.text(coord[0] - 0.001, coord[1] + 0.001, str(name), ha="right")

    plt.legend()
    plt.xlabel("Latitude")
    plt.ylabel("Longitude")
    plt.title(f"Cycleable Trip Network (n={n}) from Target Node {target_node}")
    plt.tight_layout()
    plt.show()


def networkx_check(G: nx.Graph):
    print("NetworkX Graph sanity check:\n")
    print(f"Graph is connected: {nx.is_connected(G)}")
    print(f"Number of nodes: {G.number_of_nodes()}")
    print(f"Number of edges: {G.number_of_edges()}")

    pos = nx.get_node_attributes(G, "pos")
    plt.figure(figsize=(5, 5))
    nx.draw(G, pos, with_labels=True, node_size=50, node_color="lightblue", font_size=8)

    random_edges = random.sample(list(G.edges(data=True)), min(10, G.number_of_edges()))
    print("\nRandom edges:")
    for edge in random_edges:
        print(edge)


# ======================================================
# 3. Graph building heuristics (Simha)
# ======================================================

def haversine_distance(coord1, coord2) -> float:
    lat1, lon1 = map(radians, coord1)
    lat2, lon2 = map(radians, coord2)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    c = 2 * atan2(sqrt(a), sqrt(1 - a))
    return 6373 * c  # km


def triangulation_heuristic(selected_rows: pd.DataFrame) -> List[Edge]:
    points = np.array([json.loads(latlog) for latlog in selected_rows["Latlog"]])
    tri = Delaunay(points)

    edges_idx: Set[Tuple[int, int]] = set()
    for simplex in tri.simplices:
        edges_idx.add(tuple(sorted([simplex[0], simplex[1]])))
        edges_idx.add(tuple(sorted([simplex[1], simplex[2]])))
        edges_idx.add(tuple(sorted([simplex[2], simplex[0]])))

    index_to_node = {
        index: row["name"]
        for index, row in selected_rows.reset_index().iterrows()
    }
    edges = [
        (index_to_node[i], index_to_node[j])
        for (i, j) in edges_idx
    ]
    return edges


def mst_heuristic(selected_rows: pd.DataFrame) -> List[Edge]:
    coord_lookup = selected_rows.set_index("name")[["lat", "lon"]].to_dict("index")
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


def hub_and_spoke_heuristic(selected_rows: pd.DataFrame, target_node: int) -> List[Edge]:
    not_hub_nodes = selected_rows[selected_rows["name"] != target_node]
    edges = [(row["name"], target_node) for _, row in not_hub_nodes.iterrows()]
    return edges


def tree_heuristic(selected_rows: pd.DataFrame, n: int, target_node: int) -> List[Edge]:
    hub_node = selected_rows[selected_rows["name"] == target_node]
    not_hub_nodes = selected_rows[selected_rows["name"] != target_node]
    all_nodes = pd.concat([hub_node, not_hub_nodes])

    all_nodes["latitude_rad"] = all_nodes["lat"].apply(radians)
    all_nodes["longitude_rad"] = all_nodes["lon"].apply(radians)

    coords_rad = all_nodes[["latitude_rad", "longitude_rad"]].to_numpy()
    distance_matrix = pd.DataFrame(
        pairwise_distances(coords_rad, metric="haversine") * 6373,
        index=all_nodes["name"],
        columns=all_nodes["name"],
    )

    edges: List[Edge] = []
    visited = set([target_node])
    queue = [target_node]

    while queue:
        current = queue.pop(0)
        if current not in distance_matrix.index:
            continue
        neighbors = (
            distance_matrix.loc[current]
            .drop(index=visited, errors="ignore")
            .sort_values()
            .head(n)
            .index.tolist()
        )
        for neighbor in neighbors:
            edges.append((neighbor, current))
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)

    return edges


def networkx_initialization(
    selected_rows: pd.DataFrame,
    flows: pd.DataFrame,
    edges: List[Edge],
) -> nx.Graph:
    node_attributes = {
        row["name"]: {"pos": (row["lat"], row["lon"])}
        for _, row in selected_rows.iterrows()
    }

    G = nx.Graph()
    for node, attr in node_attributes.items():
        G.add_node(node, **attr)

    for node1, node2 in edges:
        lat1, lon1 = node_attributes[node1]["pos"]
        lat2, lon2 = node_attributes[node2]["pos"]
        distance = geodesic((lat1, lon1), (lat2, lon2)).kilometers
        G.add_edge(node1, node2, distance=distance, flow=0)

    flows_by_target = defaultdict(list)
    for _, row in flows.iterrows():
        flows_by_target[row["dest"]].append((row["origin"], row["count"]))

    for target, flows_list in flows_by_target.items():
        edge_flow_accumulator = defaultdict(int)
        for origin, flow_value in flows_list:
            if origin == target or origin not in G or target not in G:
                continue
            try:
                path = nx.shortest_path(
                    G, source=origin, target=target, weight="distance"
                )
                for i in range(len(path) - 1):
                    u, v = path[i], path[i + 1]
                    edge = tuple(sorted((u, v)))
                    edge_flow_accumulator[edge] += flow_value
            except nx.NetworkXNoPath:
                continue

        for (u, v), flow in edge_flow_accumulator.items():
            G[u][v]["flow"] += flow

    return G


# ======================================================
# 4. Optimization metrics + J_obj
# ======================================================

AVG_BIKE_SPEED = 19.47306  # km/h
COST_PER_KM = 1_223_000    # $/km


def compute_total_flow(subgraph: nx.Graph) -> float:
    return float(sum(data.get("flow", 0) for _, _, data in subgraph.edges(data=True)))


def compute_avg_time(subgraph: nx.Graph) -> float:
    # If hub (target) not in subgraph, treat as infeasible
    if len(subgraph.nodes) == 0:
        return float("inf")

    # We will assume that in practice you always include the hub in the graph
    # and compute Dij-weighted average commute time indirectly via flows:
    # identical to your original compute_avg_time
    shortest_paths = nx.single_source_dijkstra_path_length(
        subgraph, source=min(subgraph.nodes), weight="distance"
    )

    total_time = 0.0
    total_flow = 0.0
    for node, time_to_target in shortest_paths.items():
        for _, edge_data in subgraph[node].items():
            flow = edge_data.get("flow", 0.0)
            total_time += (time_to_target / AVG_BIKE_SPEED) * flow
            total_flow += flow

    if total_flow == 0:
        return float("inf")

    return float(total_time / total_flow)


def compute_total_cost(subgraph: nx.Graph) -> float:
    return float(
        sum(
            data.get("distance", 0.0) * COST_PER_KM
            for _, _, data in subgraph.edges(data=True)
        )
    )


def _normalize_Z(Z: float, Z_min: float, Z_max: float) -> float:
    if Z_max <= Z_min:
        return 0.0
    z_tilde = (Z - Z_min) / (Z_max - Z_min)
    return float(np.clip(z_tilde, 0.0, 1.0))


def compute_J_obj(
    gm: "GraphMonitor",
    w: np.ndarray,
    *,
    F_min: float,
    F_max: float,
    T_min: float,
    T_max: float,
    C_min: float,
    C_max: float,
) -> float:
    """
    J_obj(G; w) = w_F * F̃(G) - w_T * T̃(G) - w_C * C̃(G)

    This is the scalar objective that BOTH:
      - the RL environment, and
      - Connor's cost_function(...)
    will maximize.
    """
    w = np.asarray(w, dtype=float)
    assert w.shape[0] == 3, "w must be (w_F, w_T, w_C)"

    G_active = gm.get_active_graph()

    F_val = compute_total_flow(G_active)
    T_val = compute_avg_time(G_active)
    C_val = compute_total_cost(G_active)

    F_tilde = _normalize_Z(F_val, F_min, F_max)
    T_tilde = _normalize_Z(T_val, T_min, T_max)
    C_tilde = _normalize_Z(C_val, C_min, C_max)

    w_F, w_T, w_C = w
    J = w_F * F_tilde - w_T * T_tilde - w_C * C_tilde
    return float(J)


def compute_FTC_bounds(
    selected_rows: pd.DataFrame,
    filtered_flows: pd.DataFrame,
    target_node: int,
) -> Dict[str, float]:
    """
    Use your 4 heuristics to estimate global min/max bounds for F, T, C.
    """
    heuristics_edges = [
        ("triangulation", triangulation_heuristic(selected_rows)),
        ("mst", mst_heuristic(selected_rows)),
        ("hub_and_spoke", hub_and_spoke_heuristic(selected_rows, target_node)),
        ("tree", tree_heuristic(selected_rows, 5, target_node)),
    ]

    flows = []
    times = []
    costs = []

    for name, edges in heuristics_edges:
        G = networkx_initialization(selected_rows, filtered_flows, edges)
        flows.append(compute_total_flow(G))
        times.append(compute_avg_time(G))
        costs.append(compute_total_cost(G))

    F_min, F_max = float(min(flows)), float(max(flows))
    T_min, T_max = float(min(times)), float(max(times))
    C_min, C_max = float(min(costs)), float(max(costs))

    return {
        "F_min": F_min,
        "F_max": F_max,
        "T_min": T_min,
        "T_max": T_max,
        "C_min": C_min,
        "C_max": C_max,
    }


# ======================================================
# 5. GraphMonitor (same semantics as my notebook)
# ======================================================

@dataclass
class GraphMonitor:
    edges: List[Edge]
    selected_rows: Any
    filtered_flows: Any
    name: str = "triangulated_graph"

    F_min: float = 0.0
    F_max: float = 1.0
    T_min: float = 0.0
    T_max: float = 1.0
    C_min: float = 0.0
    C_max: float = 1.0

    def __post_init__(self) -> None:
        self.base_graph: nx.Graph = networkx_initialization(
            self.selected_rows,
            self.filtered_flows,
            self.edges,
        )

        for _, _, data in self.base_graph.edges(data=True):
            data.setdefault("active", True)

        self.build_edge_index()

    # --- edge indexing ---
    def build_edge_index(self) -> None:
        self.edge_list: List[Edge] = []
        self.edge_to_idx: Dict[Edge, int] = {}
        for u, v in self.base_graph.edges():
            if not self.base_graph.is_directed() and u > v:
                key = (v, u)
            else:
                key = (u, v)
            if key not in self.edge_to_idx:
                idx = len(self.edge_list)
                self.edge_list.append(key)
                self.edge_to_idx[key] = idx

    def edge_from_action(self, action_idx: int) -> Edge:
        return self.edge_list[action_idx]

    def action_from_edge(self, u: Node, v: Node) -> int:
        if not self.base_graph.is_directed() and u > v:
            u, v = v, u
        return self.edge_to_idx[(u, v)]

    # --- active graph views ---
    def get_active_edges(self) -> Set[Edge]:
        active_edges: Set[Edge] = set()
        for u, v, data in self.base_graph.edges(data=True):
            if data.get("active", True):
                if not self.base_graph.is_directed() and u > v:
                    active_edges.add((v, u))
                else:
                    active_edges.add((u, v))
        return active_edges

    def get_active_graph(self) -> nx.Graph:
        active_edges = [
            (u, v)
            for (u, v) in self.base_graph.edges
            if self.base_graph[u][v].get("active", True)
        ]
        G_active = self.base_graph.edge_subgraph(active_edges).copy()
        for n, data in self.base_graph.nodes(data=True):
            if n not in G_active:
                G_active.add_node(n, **data)
        return G_active

    # --- dynamic bounds + objective ---
    def update_bounds(self, F_val: float, T_val: float, C_val: float) -> None:
        self.F_min = min(self.F_min, F_val)
        self.F_max = max(self.F_max, F_val)
        self.T_min = min(self.T_min, T_val)
        self.T_max = max(self.T_max, T_val)
        self.C_min = min(self.C_min, C_val)
        self.C_max = max(self.C_max, C_val)

    def get_bounds(self) -> Dict[str, float]:
        return {
            "F_min": self.F_min,
            "F_max": self.F_max,
            "T_min": self.T_min,
            "T_max": self.T_max,
            "C_min": self.C_min,
            "C_max": self.C_max,
        }

    def compute_metrics(self, w: np.ndarray, **J_kwargs):
        G_active = self.get_active_graph()
        F_val = compute_total_flow(G_active)
        T_val = compute_avg_time(G_active)
        C_val = compute_total_cost(G_active)

        self.update_bounds(F_val, T_val, C_val)

        bounds_kwargs = {
            "F_min": self.F_min,
            "F_max": self.F_max,
            "T_min": self.T_min,
            "T_max": self.T_max,
            "C_min": self.C_min,
            "C_max": self.C_max,
        }
        merged_kwargs = {**J_kwargs, **bounds_kwargs}
        J_val = compute_J_obj(self, w, **merged_kwargs)
        return J_val, F_val, T_val, C_val

    # --- edge activation ---
    def set_edge_active(self, u: Node, v: Node, active: bool = True) -> None:
        if not self.base_graph.has_edge(u, v):
            if not self.base_graph.is_directed() and self.base_graph.has_edge(v, u):
                u, v = v, u
            else:
                raise KeyError(f"Edge ({u}, {v}) not found.")
        self.base_graph[u][v]["active"] = active

    def set_active_edges(self, edges_to_keep: Iterable[Edge]) -> None:
        edges_to_keep = set(
            (min(u, v), max(u, v)) if not self.base_graph.is_directed() else (u, v)
            for (u, v) in edges_to_keep
        )
        for u, v in self.base_graph.edges:
            key = (min(u, v), max(u, v)) if not self.base_graph.is_directed() else (u, v)
            self.base_graph[u][v]["active"] = (key in edges_to_keep)

    # --- connectivity ---
    def is_connected(self) -> bool:
        G_active = self.get_active_graph()
        if G_active.number_of_nodes() == 0:
            return False
        return nx.is_connected(G_active)

    def num_components(self) -> int:
        G_active = self.get_active_graph()
        if G_active.number_of_nodes() == 0:
            return 0
        return nx.number_connected_components(G_active)

    def assert_single_component(self) -> None:
        kappa = self.num_components()
        if kappa != 1:
            raise RuntimeError(
                f"Graph '{self.name}' must have exactly 1 component, has {kappa}."
            )

    # --- visualization wrappers ---
    def show_map(self, target_node: int):
        active_edges = list(self.get_active_edges())
        return map_function(self.selected_rows, active_edges, target_node)

    def show_folium(self, target_node: int, target_node_coordinates):
        active_edges = list(self.get_active_edges())
        return folium_map(
            active_edges,
            target_node,
            target_node_coordinates,
            self.selected_rows,
        )

    def run_networkx_check(self, active_only: bool = True):
        G_to_check = self.get_active_graph() if active_only else self.base_graph
        return networkx_check(G_to_check)

    # --- NEW: conversion to PyG Data (Connor's format) ---
    def to_pyg_data(self) -> Tuple[Data, Dict[Node, int]]:
        """
        Build a torch_geometric.data.Data object representing the *full* candidate
        graph (triangulation) that Connor's GNN can consume.

        - x: [N, N] adjacency row as node features (same style as Connor's demo)
        - edge_index: [2, E] using *one* directed edge per undirected edge
        - y: dummy zeros (RL, no supervised labels)
        """
        nodes_sorted = sorted(self.base_graph.nodes())
        node_to_idx = {node: i for i, node in enumerate(nodes_sorted)}
        idx_to_node = {i: node for node, i in node_to_idx.items()}

        N = len(nodes_sorted)
        adj = np.zeros((N, N), dtype=np.float32)
        for u, v in self.base_graph.edges():
            iu, iv = node_to_idx[u], node_to_idx[v]
            adj[iu, iv] = 1.0
            adj[iv, iu] = 1.0

        x = torch.from_numpy(adj)

        edge_index_list = []
        for (u, v) in self.edge_list:
            iu, iv = node_to_idx[u], node_to_idx[v]
            edge_index_list.append([iu, iv])

        edge_index = torch.tensor(edge_index_list, dtype=torch.long).t().contiguous()
        y = torch.zeros(edge_index.size(1), dtype=torch.float32)

        data = Data(x=x, edge_index=edge_index, y=y)
        data.node_to_idx = node_to_idx
        data.idx_to_node = idx_to_node
        data.num_nodes = N

        # We will attach gm/w/bounds later in build_cyclopt_pyg_instance()
        return data, node_to_idx


# ======================================================
# 6. RL environment (baseline, Optinal)
# ======================================================

class GraphPruningEnv:
    """
    My original RL environment (kept here so you can still run
    non-GNN RL baselines). Unchanged reward design.
    """

    def __init__(
        self,
        gm_template: GraphMonitor,
        w: np.ndarray,
        reward_mode: str = "dense",
        max_steps: Optional[int] = 400,
        alpha: float = 1.0,
        eta: float = 0.0,
        **J_kwargs,
    ):
        if not hasattr(gm_template, "edge_list"):
            gm_template.build_edge_index()

        self.gm_template = gm_template
        self.w = np.asarray(w, dtype=float)
        self.reward_mode = reward_mode
        self.max_steps = max_steps
        self.alpha = alpha
        self.eta = eta
        self.J_kwargs = J_kwargs

        self.n_edges = len(self.gm_template.edge_list)
        self.stop_action = self.n_edges

        self.gm: Optional[GraphMonitor] = None
        self.t: int = 0
        self.J_curr: float = 0.0

    def _make_obs(self) -> dict:
        active_edges = self.gm.get_active_edges()
        valid_edges = self.gm.get_active_edges()  # placeholder: use bridges() if needed

        active_mask = np.zeros(self.n_edges, dtype=np.int8)
        valid_mask = np.zeros(self.n_edges, dtype=np.int8)

        active_edges_set = set(active_edges)
        valid_edges_set = set(valid_edges)

        for idx, e in enumerate(self.gm.edge_list):
            if e in active_edges_set:
                active_mask[idx] = 1
            if e in valid_edges_set:
                valid_mask[idx] = 1

        return {"active_mask": active_mask, "valid_mask": valid_mask}

    def reset(self, w: Optional[np.ndarray] = None):
        self.gm = copy.deepcopy(self.gm_template)
        if w is not None:
            self.w = np.asarray(w, dtype=float)
        self.t = 0

        J0, F0, T0, C0 = self.gm.compute_metrics(self.w, **self.J_kwargs)
        self.J_curr = J0

        obs = self._make_obs()
        info = {"J_obj": J0, "F": F0, "T": T0, "C": C0}
        return obs, info

    def step(self, action: int):
        assert self.gm is not None, "Call reset() before step()."

        info = {
            "J_obj": None,
            "F": None,
            "T": None,
            "C": None,
            "Termination_Criteria": None,
            "step": self.t,
            "removed_edge": None,
            "invalid_action": False,
            "stopped": False,
            "no_valid_removals": False,
            "truncated_max_steps": False,
        }
        done = False

        # STOP
        if action == self.stop_action:
            J_now, F_val, T_val, C_val = self.gm.compute_metrics(self.w, **self.J_kwargs)
            self.J_curr = J_now
            reward = float(self.J_curr) if self.reward_mode == "sparse" else 0.0

            info["stopped"] = True
            info["Termination_Criteria"] = "STOP"
            obs = self._make_obs()
            info["J_obj"] = J_now
            info["F"] = F_val
            info["T"] = T_val
            info["C"] = C_val
            return obs, reward, True, info

        # Invalid action index
        if not (0 <= action < self.n_edges):
            info["invalid_action"] = True
            info["Termination_Criteria"] = "Invalid Action"
            obs = self._make_obs()
            info["J_obj"] = self.J_curr
            return obs, -1.0, True, info

        e = self.gm.edge_from_action(action)

        # Apply removal
        self.gm.set_edge_active(*e, active=False)
        self.t += 1
        info["step"] = self.t
        info["removed_edge"] = e

        J_new, F_val, T_val, C_val = self.gm.compute_metrics(self.w, **self.J_kwargs)
        if self.reward_mode == "dense":
            reward = self.alpha * (J_new - self.J_curr) - self.eta
        elif self.reward_mode == "sparse":
            reward = 0.0
        else:
            raise ValueError(f"Unknown reward_mode: {self.reward_mode}")
        self.J_curr = J_new

        # Termination conditions
        if self.max_steps is not None and self.t >= self.max_steps:
            done = True
            info["truncated_max_steps"] = True
            info["Termination_Criteria"] = f"Max Steps = {self.max_steps}"
            if self.reward_mode == "sparse":
                reward = float(self.J_curr)

        obs = self._make_obs()
        info["J_obj"] = J_new
        info["F"] = F_val
        info["T"] = T_val
        info["C"] = C_val
        return obs, float(reward), done, info


# ======================================================
# 7. High-level helper for Connor: build PyG data + meta
# ======================================================

def build_cyclopt_pyg_instance(
    data_folder: str = "raw_data/",
    target_node: int = 1072,
    w: Sequence[float] = (0.7, 0.2, 0.1),
):
    """
    One-stop function that:
      1) loads the Map instance
      2) computes F/T/C bounds via heuristics
      3) builds a trianguated GraphMonitor
      4) converts it to a PyG Data object (x, edge_index)
      5) attaches GraphMonitor + weights as attributes on `data`

    Returns
    -------
    data : torch_geometric.data.Data
        PyG graph for Connor's GNN (with extra attributes: gm_template, w, bounds).
    node_to_idx : dict
        Mapping from original node IDs -> PyG node indices.
    gm : GraphMonitor
        Underlying GraphMonitor (if you want to use the RL env as well).
    bounds : dict
        {"F_min","F_max","T_min","T_max","C_min","C_max"}
    """
    selected_rows, filtered_flows, target_node, target_coords = load_cycle_data(
        data_folder=data_folder,
        target_node=target_node,
    )

    bounds = compute_FTC_bounds(selected_rows, filtered_flows, target_node)

    edges = triangulation_heuristic(selected_rows)
    gm = GraphMonitor(
        edges=edges,
        selected_rows=selected_rows,
        filtered_flows=filtered_flows,
        name="triangulated_graph",
        **bounds,
    )
    gm.assert_single_component()

    data, node_to_idx = gm.to_pyg_data()

    # Attach metadata for cost_function
    data.gm_template = gm
    data.w = np.asarray(w, dtype=float)
    data.F_min = bounds["F_min"]
    data.F_max = bounds["F_max"]
    data.T_min = bounds["T_min"]
    data.T_max = bounds["T_max"]
    data.C_min = bounds["C_min"]
    data.C_max = bounds["C_max"]
    data.target_node = target_node
    data.target_coords = target_coords

    return data, node_to_idx, gm, bounds


# ======================================================
# 8. Core piece for Connor: cost_function(data, action)
# ======================================================

def cost_function(data: Data, action: torch.Tensor) -> float:
    """
    This is the function Connor's rl_train_step() will call.

    Parameters
    ----------
    data : Data
        Must be produced by build_cyclopt_pyg_instance(). It is assumed to
        contain attributes:
            - gm_template : GraphMonitor
            - w           : np.ndarray shape (3,)
            - idx_to_node : dict[int -> original node id]
            - F_min,...,C_max : bounds for normalization
    action : torch.Tensor
        Bernoulli sample over LEN(edge_index) edges (0/1 or probabilities).

    Returns
    -------
    reward : float
        J_obj(G; w) for the subgraph defined by `action`.

    Semantics
    ---------
    - We build a fresh GraphMonitor copy.
    - Keep all edges for which action[e] == 1.
    - Enforce connectivity: if disconnected or no edges chosen, return a big penalty.
    - Otherwise compute J_obj using the same compute_J_obj as the RL env.
    """
    gm_template: GraphMonitor = data.gm_template
    w = np.asarray(data.w, dtype=float)

    gm = copy.deepcopy(gm_template)

    edge_index = data.edge_index
    idx_to_node = data.idx_to_node
    action_np = action.detach().cpu().numpy()

    edges_to_keep: List[Edge] = []
    for k, a in enumerate(action_np):
        if a >= 0.5:  # treat Bernoulli sample >=0.5 as "keep edge"
            i_idx = int(edge_index[0, k])
            j_idx = int(edge_index[1, k])
            u = idx_to_node[i_idx]
            v = idx_to_node[j_idx]
            edges_to_keep.append((u, v))

    # If the policy picks no edges, or connectivity is broken, give strong penalty
    if not edges_to_keep:
        return -1e6

    gm.set_active_edges(edges_to_keep)

    if not gm.is_connected():
        return -1e6

    # Use dynamic bounds inside gm.compute_metrics,
    # but we also pass initial bounds for stability
    J, F_val, T_val, C_val = gm.compute_metrics(
        w,
        F_min=data.F_min,
        F_max=data.F_max,
        T_min=data.T_min,
        T_max=data.T_max,
        C_min=data.C_min,
        C_max=data.C_max,
    )
    return float(J)
