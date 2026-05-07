#!/usr/bin/env python
# coding: utf-8

# # 0. Setup

# In[4]:


pip install -r requirements_windows.txt


# In[1]:


# General
import json
import random
import time
import random


# Data processing
import pandas as pd
import numpy as np

# Working with lat & long distances
from geopy.distance import geodesic
from sklearn.metrics import pairwise_distances
from math import radians
from math import radians, sin, cos, sqrt, atan2

# Triangulation
from scipy.spatial import Delaunay

# Graph-building
import networkx as nx
from collections import defaultdict

# Optimization
# from pymoo.core.problem import Problem
# from pymoo.optimize import minimize
# from pymoo.core.sampling import Sampling
# from pymoo.algorithms.moo.nsga2 import NSGA2
# from pymoo.operators.crossover.sbx import SBX
# from pymoo.operators.mutation.pm import PM
# from pymoo.algorithms.soo.nonconvex.ga import GA

# Visualization
import folium
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


# # 1. Data Loading & Processing

# In[3]:


data_folder = "Data/"


# - Extracting all trips that connect to the University of Waterloo as an origin
# - For symmetrical trips (two trips that share the same origin & destination), combine them into one trip, and add their 'count' together (i.e combing the traffic of people traveling to and from those points)
# 

# In[4]:


location_df = pd.read_excel( data_folder + "Cycleable trips.xlsx", sheet_name=1)
flows_df = pd.read_excel(data_folder + "Cycleable trips.xlsx", sheet_name=2)

# Combine trips that are symmetric, and add their traveler counts together
flows_df['sorted_pair'] = flows_df.apply(lambda row: tuple(sorted([row['origin'], row['dest']])), axis=1)
aggregated_flows = flows_df.groupby('sorted_pair')['count'].sum().reset_index()
aggregated_flows[['origin', 'dest']] = pd.DataFrame(aggregated_flows['sorted_pair'].tolist(), index=aggregated_flows.index)
aggregated_flows = aggregated_flows[['origin', 'dest', 'count']]


target_node = 7042 #UW node
# Trips connected to UW (7042)
filtered_flows = aggregated_flows[(aggregated_flows['origin'] == target_node) | (aggregated_flows['dest'] == target_node)]

# Extract unique nodes
unique_nodes = pd.unique(filtered_flows[['origin', 'dest']].values.ravel('K'))

# Load and filter node locations
selected_rows = location_df[location_df['name'].isin(unique_nodes)]
selected_rows['Latlog'] = "[" + selected_rows["lat"].astype(str) + "," + selected_rows["lon"].astype(str) + "]"

target_node_id_l = selected_rows.loc[selected_rows['name'] == target_node]
target_node_id = target_node_id_l.index[0]
target_node_coordinates = [selected_rows.loc[target_node_id,"lat"], selected_rows.loc[target_node_id,"lon"]]


# In[5]:


print(filtered_flows)


# In[6]:


import folium
import json

def folium_flow_map(graph, selected_rows, center_node=7042, zoom=14):
    # Ensure all node names are native int, and coordinates are native float
    name_to_coords = {}
    for _, row in selected_rows.iterrows():
        try:
            name = int(row['name'])  # convert to native int
            coords = json.loads(row['Latlog'])
            coords = [float(coords[0]), float(coords[1])]  # convert to native float
            name_to_coords[name] = coords
        except Exception as e:
            print(f"Skipping row due to error: {e}")

    # Relabel graph nodes to native int
    graph = nx.relabel_nodes(graph, lambda x: int(x))

    # Center map
    center = name_to_coords.get(center_node, [43.4723, -80.5449])
    m = folium.Map(location=center, zoom_start=zoom)



    # Add edges with flow-based thickness
    for u, v, data in graph.edges(data=True):
        if u in name_to_coords and v in name_to_coords:
            flow = data.get('flow', 1)
            weight = max(1, min(float(flow), 10))  # clamp and convert to float
            folium.PolyLine(
                locations=[name_to_coords[u], name_to_coords[v]],
                color='green',
                weight=weight,
                opacity=0.7,
                popup=f"{u} → {v}, flow: {flow}"
            ).add_to(m)
       # Add node markers
    for name, coord in name_to_coords.items():
        color = 'red' if name == center_node else 'blue'
        folium.CircleMarker(
            location=coord,
            radius=5,
            color=color,
            fill=True,
            fill_color=color,
            popup=f"Node {name}"
        ).add_to(m)

    return m

################################################################################
################################################################################

def folium_map(edges,target_node,target_node_coordinates):
  # Create a mapping from node name to coordinates
  name_to_coords = dict(zip(selected_rows['name'], selected_rows['Latlog'].apply(json.loads)))

  # Center map on target_node
  center = name_to_coords.get(target_node, target_node_coordinates)  # fallback to UW coords
  m = folium.Map(location=center, zoom_start=14)

  # Add markers for each node
  for name, coord in name_to_coords.items():
      color = 'red' if name == target_node else 'blue'
      folium.CircleMarker(
          location=coord,
          radius=6,
          color=color,
          fill=True,
          fill_color=color,
          popup=f"Node {name}"
      ).add_to(m)

  # Draw edges from connections list
  for a, b in edges:  # connections = [(7001, 7042), (7002, 7042), (7003, 7001), ...]
      if a in name_to_coords and b in name_to_coords:
          folium.PolyLine(
              locations=[name_to_coords[a], name_to_coords[b]],
              color='gray',
              weight=2,
              opacity=0.6
          ).add_to(m)

  # Display map
  return m

################################################################################
################################################################################

def map_function(selected_rows,edges,target_node):
  # Extract coordinates from Latlog column
  selected_rows['coords'] = selected_rows['Latlog'].apply(json.loads)

  n = len(selected_rows.index)
  points = np.array(selected_rows['coords'].tolist())

  # Create a mapping from node name to coordinates
  name_to_coords = dict(zip(selected_rows['name'], selected_rows['coords']))

  # Plot setup
  plt.figure(figsize=[15, 15])

  # Draw edges from connection list
  for a, b in edges:  # connections = [(7001, 7042), (7002, 7042), (7003, 7001), ...]
      if a in name_to_coords and b in name_to_coords:
          x_vals = [name_to_coords[a][0], name_to_coords[b][0]]
          y_vals = [name_to_coords[a][1], name_to_coords[b][1]]
          plt.plot(x_vals, y_vals, 'blue')

  # Plot points
  plt.plot(points[:, 0], points[:, 1], 'o',color='green')

  # Highlight target_node
  target_node_point = name_to_coords.get(target_node)
  if target_node_point:
      plt.plot(target_node_point[0], target_node_point[1], 'ro', markersize=12, label="University of Waterloo")

  # Label the points
  for name, coord in name_to_coords.items():
      plt.text(coord[0]-0.001, coord[1]+0.001, name, ha='right')

  # titles
  plt.legend()
  plt.xlabel('Latitude')
  plt.ylabel('Longitude')
  plt.title(f'Cycleable Trip Network (n={n}) from University of Waterloo')
  plt.show()
################################################################################
################################################################################
# Haversine distance function
def haversine_distance(coord1, coord2):
    # Convert decimal degrees to radians
    lat1, lon1 = map(radians, coord1)
    lat2, lon2 = map(radians, coord2)

    # Haversine formula
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * atan2(sqrt(a), sqrt(1 - a))
    return 6373 * c  # Earth radius in km


################################################################################
################################################################################

def networkx_installization(selected_rows, flows, edges):
    # Step 1: Create node attributes
    node_attributes = {
        row['name']: {'pos': (row['lat'], row['lon'])}
        for _, row in selected_rows.iterrows()
    }

    # Step 2: Initialize undirected graph and add nodes
    G = nx.Graph()
    for node, attr in node_attributes.items():
        G.add_node(node, **attr)

    # Step 3: Add edges with distance and initialize flow to 0
    for node1, node2 in edges:
        lat1, lon1 = node_attributes[node1]['pos']
        lat2, lon2 = node_attributes[node2]['pos']
        distance = geodesic((lat1, lon1), (lat2, lon2)).kilometers
        G.add_edge(node1, node2, distance=distance, flow=0)

    # Step 4: Group flows by target node
    flows_by_target = defaultdict(list)
    for _, row in flows.iterrows():
        flows_by_target[row['dest']].append((row['origin'], row['count']))

    # Step 5: For each target node, accumulate flow along shortest paths
    for target, flows in flows_by_target.items():
        # Track cumulative flow on each edge for this target
        edge_flow_accumulator = defaultdict(int)

        for origin, flow_value in flows:
            if origin == target or origin not in G or target not in G:
                continue
            try:
                path = nx.shortest_path(G, source=origin, target=target, weight='distance')
                # Traverse path and accumulate flow
                for i in range(len(path) - 1):
                    u, v = path[i], path[i + 1]
                    edge = tuple(sorted((u, v)))
                    edge_flow_accumulator[edge] += flow_value
            except nx.NetworkXNoPath:
                continue

        # After all origins to this target are processed, update edge flows
        for (u, v), flow in edge_flow_accumulator.items():
            G[u][v]['flow'] += flow

    return G



def networkx_check(G):
  print("NetworkX Graph sanity check:\n")

  # Graph properties
  print(f"Graph is connected: {nx.is_connected(G)}")
  print(f"Number of nodes: {G.number_of_nodes()}")
  print(f"Number of edges: {G.number_of_edges()}")

  # # Quick visualization
  pos = nx.get_node_attributes(G, 'pos')
  plt.figure(figsize=(5, 5))
  nx.draw(G, pos, with_labels=True, node_size=50, node_color='lightblue', font_size=8)

  # Print a random sample of 10 edges to double check properties
  # If they have a flow count in the original dataset, it should appear here
  random_edges = random.sample(list(G.edges(data=True)), 10)
  print(f"\nRandom {10} edges:")
  for edge in random_edges:
      print(edge)
################################################################################
################################################################################



# # 2. Building Graph
# 

# ## Initilization Methods of Graph:
# ### 2.1.1 Triangulation

# Right now, we have a set of starting and ending points for each cycleable segment.
# 
# - Use Triangulation as a pre-processing step to build a connected graph from these segments.
# 

# In[7]:


def triangulation_heurstic(selected_rows):
  # Prepare coordinates by lat & long for triangulation
  points = np.array([json.loads(latlog) for latlog in selected_rows['Latlog']])

  # Triangulation
  tri = Delaunay(points)

  # Extract unique edges from triangulation
  edges = set()

  for simplex in tri.simplices:
      edges.add(tuple(sorted([simplex[0], simplex[1]])))
      edges.add(tuple(sorted([simplex[1], simplex[2]])))
      edges.add(tuple(sorted([simplex[2], simplex[0]])))

  edges = list(edges)

  # Convert edges from using indices to Node IDs from cycling data
  # Each edge is defined by two nodes: [ (7133, 7134), ... ]
  index_to_node = {index: row['name'] for index, row in selected_rows.reset_index().iterrows()}
  edges = [(index_to_node[edge[0]], index_to_node[edge[1]]) for edge in edges]
  return edges


# In[8]:


edges = triangulation_heurstic(selected_rows)


# In[9]:


map_function(selected_rows,edges,target_node)


# In[10]:


folium_map(edges,target_node,target_node_coordinates)


# In[11]:


G = networkx_installization(selected_rows, filtered_flows,edges)
networkx_check(G)


# ### Other Initialization Methods

# #### 2.1.2 Minimum Spanning Tree

# In[60]:


def mst_heuristic(selected_rows):
  # Build coordinate lookup
  coord_lookup = selected_rows.set_index('name')[['lat', 'lon']].to_dict('index')

  edges = triangulation_heurstic(selected_rows)


  # Build graph with weighted edges
  G = nx.Graph()
  for a, b in edges:
      if a in coord_lookup and b in coord_lookup:
          dist = haversine_distance(list(coord_lookup[a].values()), list(coord_lookup[b].values()))
          G.add_edge(a, b, weight=dist)

  # Compute MST
  mst = nx.minimum_spanning_tree(G)

  # Extract MST edges
  #mst_edges = list(mst.edges(data=True))
  mst_edges = list(mst.edges())
  return mst_edges


# In[61]:


# edge_mst = mst_heuristic(selected_rows)

# map_function(selected_rows,edge_mst,target_node)
# folium_map(edge_mst,target_node,target_node_coordinates)

# G = networkx_installization(selected_rows, filtered_flows,edge_mst)
# networkx_check(G)


# #### 2.1.3 Hub and Spoke

# In[62]:


def hub_and_spoke_heuristic(selected_rows,target_node):
  #node_7042 = selected_rows[selected_rows['name'] == target_node]
  not_hub_nodes = selected_rows[selected_rows['name'] != target_node]

  # Create list of tuples: (other_node_name, hub_node_name)
  edges = [(row['name'], target_node) for _, row in not_hub_nodes.iterrows()] # change 7042's name
  return edges


# In[63]:


# edges_hs = hub_and_spoke_heuristic(selected_rows,target_node)

# map_function(selected_rows,edges_hs,target_node)
# folium_map(edges_hs,target_node,target_node_coordinates)

# G = networkx_installization(selected_rows, filtered_flows,edges_hs)
# networkx_check(G)


# #### 2.1.4 Tree

# In[64]:


def tree_heuristic(selected_rows,n,target_node):
  hub_node = selected_rows[selected_rows['name'] == target_node]
  not_hub_nodes = selected_rows[selected_rows['name'] != target_node]

    # Combine all nodes
  all_nodes = pd.concat([hub_node, not_hub_nodes])

  # Convert lat/lon to radians
  all_nodes['latitude_rad'] = all_nodes['lat'].apply(radians)
  all_nodes['longitude_rad'] = all_nodes['lon'].apply(radians)

  # Compute Haversine distance matrix (Earth radius ≈ 6373 km)
  coords_rad = all_nodes[['latitude_rad', 'longitude_rad']].to_numpy()
  distance_matrix = pd.DataFrame(
      pairwise_distances(coords_rad, metric='haversine') * 6373,
      index=all_nodes['name'],
      columns=all_nodes['name']
  )

  # Initialize connection list and visited set
  edges = []
  visited = set([target_node])
  queue = [7042]

  # Expand connections iteratively
  while queue:
      current = queue.pop(0)
      if current not in distance_matrix.index:
          continue
      # Get n closest unvisited nodes
      neighbors = (
          distance_matrix.loc[current]
          .drop(index=visited, errors='ignore')
          .sort_values()
          .head(n)
          .index.tolist()
      )
      for neighbor in neighbors:
          edges.append((neighbor, current))
          if neighbor not in visited:
              visited.add(neighbor)
              queue.append(neighbor)

  # Final output
  return edges


# In[65]:


# edges_tree = tree_heuristic(selected_rows,3,target_node)

# map_function(selected_rows,edges_tree,target_node)
# folium_map(edges_tree,target_node,target_node_coordinates)

# G = networkx_installization(selected_rows, filtered_flows,edges_tree)
# networkx_check(G)


# #### 2.1.5 Tree Knitting

# In[66]:


# 1. find dist between any two nodes
  #function that outputs the distance between a tuple ofany two nodes, like  [(7576,7041)], given selected_rows df.

# 2. find middle node between any two nodes (clarify)
  # given tuple of nodes like (7576,7041) (with starting node ad=nd end node) and threshold
  # create a function that finds the node thats closest to the middle between two nodes,

  # find the middle point using haversine distance and rank the nodes by haversine distance to that points
  # return the most middle node

  # find se_dist  = distance of starting node to end node
  # se_dist_thres = se_dist*threshold
  # find sm_dist = distance starting node to proposed middle node,

  # find me_dist= distance from proposed middle node to end node


  # if sm_dist+me_dist<=se_dist*se_dist_thres
  # return list of tuples like [(starting node, middle node), (middle node to end node)]


# 3. use the things above to find 3:

  # create function with a recursive structure with the following specifications

  #  given an array with starting node name, end node name in tyuple like [(7576,7041)], and a threshold
  #  find the distance between the two nodes using haversine_distance

  #  multiply this distance by the treshold to get the max possible distance
  #  - use the "find_middle_node" function to find the middle node
  #  - if a "find_middle_node", do a recursion with two subcases
  #      with  starting node, middle node, threshold and middle node, end node, threshold
  #   continue process until threshold is exceeded
  #   output array of nodes from starting node to end node

  # given a list
  # [[(7001, 7004), (7004, 7011)], [(7701, 7074), (7404, 7012)]]

  # create a function to turn it into
  # [(7001, 7004), (7004, 7011), (7701, 7074), (7404, 7012)]

  # remove duplicate tuples in list, recall that tuple (a,b) == (b,c)


# In[67]:


def distance_between_nodes(pairs, df):
    distances = []
    for a, b in pairs:
        print("hi")
        try:
            coord_a = df.loc[df['name'] == a, ['lat', 'lon']].iloc[0].tolist()
            print(coord_a)
            coord_b = df.loc[df['name'] == b, ['lat', 'lon']].iloc[0].tolist()
            print(coord_b)

            dist = haversine_distance(coord_a, coord_b)
            distances.append(((a, b), dist))
        except IndexError:
            distances.append(((a, b), None))  # One or both nodes not found
    return distances

def find_middle_node(start, end, df, threshold=1.1):
    try:
        coord_start = df.loc[df['name'] == start, ['lat', 'lon']].iloc[0].tolist()
        coord_end = df.loc[df['name'] == end, ['lat', 'lon']].iloc[0].tolist()
    except IndexError:
        return None

    mid_lat = (coord_start[0] + coord_end[0]) / 2
    mid_lon = (coord_start[1] + coord_end[1]) / 2
    midpoint = [mid_lat, mid_lon]

    se_dist = haversine_distance(coord_start, coord_end)
    se_dist_thres = se_dist * threshold

    #candidates = df[df['name'].isin([start, end]) == False].copy()
    candidates = df[~df['name'].isin([start, end])].copy()
    candidates['mid_dist'] = candidates.apply(
        lambda row: haversine_distance([row['lat'], row['lon']], midpoint), axis=1
    )
    candidates = candidates.sort_values('mid_dist')

    for _, row in candidates.iterrows():
        middle = row['name']
        coord_mid = [row['lat'], row['lon']]
        sm_dist = haversine_distance(coord_start, coord_mid)
        me_dist = haversine_distance(coord_mid, coord_end)
        if sm_dist + me_dist <= se_dist_thres:
            return middle
    return None

def recursive_path(start, end, df, threshold=1.1):
    middle = find_middle_node(start, end, df, threshold)
    if middle is None:
        return [start, end]
    else:
        path1 = recursive_path(start, middle, df, threshold)
        path2 = recursive_path(middle, end, df, threshold)
        return path1[:-1] + path2  # avoid duplicate middle node

def recursive_main(pairs):
  for start, end in pairs:
      path = recursive_path(start, end, selected_rows, threshold=1.1)
      #print(path)
  return path
  #     print(" → ".join(map(str, path)))

def path_to_edges(path):
    return list(zip(path[:-1], path[1:]))

def flatten_and_deduplicate(edge_groups):
    seen = set()
    result = []
    for group in edge_groups:
        for a, b in group:
            edge = tuple(sorted((a, b)))  # normalize direction
            if edge not in seen:
                seen.add(edge)
                result.append((a, b))  # preserve original direction
    return result

def tree_knitting(selected_rows,target_node):
  #hub_node = selected_rows[selected_rows['name'] == target_node]
  not_hub_nodes = selected_rows[selected_rows['name'] != target_node]

  master_edge_list = []
  for i,row in not_hub_nodes.iterrows():
    pairs = [(row["name"], target_node)]
    path = recursive_main(pairs)
    edges = path_to_edges(path)
    master_edge_list.append(edges)

  #print(master_edge_list)
  edges = master_edge_list
  cleaned_edges = flatten_and_deduplicate(edges)
  return cleaned_edges


# In[68]:


# edges_tree_knit = tree_knitting(selected_rows,target_node)

# map_function(selected_rows,edges_tree_knit,target_node)
# folium_map(edges_tree_knit,target_node,target_node_coordinates)

# G = networkx_installization(selected_rows, filtered_flows,edges_tree_knit)
# networkx_check(G)


# 

# # 3. Optimization Metircs

# ## 3.1 Functions for Optimization
# 
# 1. DONE fix networkx flow function
# 
# - do dikstras between source nodes and target node
# 
# for every edge between source nodes and target node, add the source node traffic to the edge
# 
# simple additon of flow
# 
# 2. create Robustness metric
#    - DONE create n% sampler of main graph
#    - remove subgraphs
#    -  compare time with regular network
#     split network into edges
#     create penalty for # ppl not served ppl from node
# 
# 
# 3. DONE create comparison for
#     - 4 heuristics (triangulation, minimum spanning tree, hub and spoke, tree knitting),
#     - across 2 conditions (normal, remove random edges)
#     - across 3 objectives (flow,time,cost)
#     - eventually for 3 algos (baseline genetic, RL/GNN1, RL/GNN2)

# In[173]:


# Helper functions & constants for optimization

AVG_BIKE_SPEED = 19.47306  # km/h
COST_PER_KM = 1_223_000   # $/km
NON_BIKE_PATH_PENALTY = 1.1 #total time *1.1
#weights = [0.2,0.2, 0.6]
weights = [0.2,0.2, 0.2,0.2,0.2]
target_node = 7042

# Compute total flow for a subgraph
def compute_total_flow(subgraph):
    return sum(data['flow'] for _, _, data in subgraph.edges(data=True))

# Compute average commute time to UW for a subgraph
def compute_avg_time(subgraph):
    if 7042 not in subgraph:
        return float('inf')

    # Dijkstra's to find shortest paths for each commuter
    shortest_paths = nx.single_source_dijkstra_path_length(subgraph, target_node, weight='distance')

    # print(shortest_paths)

    total_time = 0
    total_flow = 0

    for node, time_to_university in shortest_paths.items():
        # print("node", node)
        # print("increment ", time_to_university)

        for neighbor, edge_data in subgraph[node].items():
            # print("neighbourhod", neighbor)
            # print("edge_data ", edge_data)


            flow = edge_data.get('flow', 0)
            total_time += (time_to_university / AVG_BIKE_SPEED) * flow
            total_flow += flow

    if total_flow == 0:
        return float('inf')

    avg_commute_time = total_time / total_flow
    return avg_commute_time

# Computer total cost for a subgraph
def compute_total_cost(subgraph):
    total_cost = sum(data['distance'] * COST_PER_KM for _, _, data in subgraph.edges(data=True))
    return total_cost


#functions for robustness
################################################################################
def sample_edge_subgraph(graph, percent):
    """
    Randomly selects n% of edges from a NetworkX graph and returns a subgraph,
    preserving edge and node attributes.

    Parameters:
        graph (nx.Graph): The input graph.
        percent (float): Percentage of edges to sample (0–100).

    Returns:
        nx.Graph: A new graph containing the sampled edges and their attributes.
    """
    all_edges = list(graph.edges(data=True))
    sample_size = int(len(all_edges) * percent / 100)
    sampled_edges = random.sample(all_edges, sample_size)

    # Create subgraph and add sampled edges with attributes
    subgraph = nx.Graph()
    subgraph.add_edges_from(sampled_edges)

    # Preserve node attributes
    for node in subgraph.nodes():
        if node in graph.nodes:
            subgraph.nodes[node].update(graph.nodes[node])

    return subgraph
def prune_unreachable(g, hub_node):
    """
    Removes all nodes and edges not reachable from the hub node.

    Parameters:
        g (nx.Graph): The input graph.
        hub_node (int or str): The hub node to preserve connectivity from.

    Returns:
        nx.Graph: A new graph containing only the connected component of the hub.
    """
    if hub_node not in g:
        raise ValueError(f"Hub node {hub_node} not found in graph.")

    # Find all nodes reachable from the hub
    reachable_nodes = nx.node_connected_component(g, hub_node)

    # Create subgraph with only reachable nodes
    return g.subgraph(reachable_nodes).copy()


def compute_avg_commute_time(graph, input_nodes, target_node, avg_bike_speed):

  # Inputs:
  #   a set of nodes ex [7134,7044,8677], Network Graph, target node
  # Process:
  #   find the average commute time between the nodes and the target node.
  # Output:
  #   average commute time between the nodes and the target node [float]


    total_time = 0
    total_flow = 0

    for node in input_nodes:
        if not nx.has_path(graph, node, target_node):
            continue  # skip unreachable nodes

        # Get shortest path length from node to target
        time_to_target = nx.dijkstra_path_length(graph, node, target_node, weight='distance')

        # Get flow from node to its neighbors (outgoing edges)
        for neighbor in graph[node]:
            edge_data = graph[node][neighbor]
            flow = edge_data.get('flow', 0)

            # Commute time weighted by flow
            total_time += (time_to_target / avg_bike_speed) * flow
            total_flow += flow

    if total_flow == 0:
        return float('inf')

    return total_time / total_flow

def compute_robustness(G,target_node):
  # Sampled graph
  G_sampled = sample_edge_subgraph(G, 97)  # n% of edges

  # Remove unconnected nodes, edges, sub_graphs not traversable from the target node
  g_pruned = prune_unreachable(G_sampled, target_node)

  # for u, v, data in g_pruned.edges(data=True):
  #     print(f"{u}-{v}: {data}")

  # Find time cost of new graph
  orginal_graph_nodes = G.nodes()
  pruned_graph_nodes = g_pruned.nodes()
  nodes_not_connected= orginal_graph_nodes-pruned_graph_nodes

  o_list = len(list(orginal_graph_nodes))
  p_list = len(list(pruned_graph_nodes))
  d_list = len(list(nodes_not_connected))

  #find flows from nodes to target node and sum#
  # cut_nodes_flow_sum = 0
  # for cut_nodes in node_diff:
  #   target_node = 7042
  #   flow = filtered_flows.loc[
  #               ((filtered_flows['origin'] == cut_nodes) & (filtered_flows['dest'] == target_node)) |
  #               ((filtered_flows['origin'] == target_node) & (filtered_flows['dest'] == cut_nodes)),
  #               'count']
  #   num = int(flow.iloc[0])
  #   cut_nodes_flow_sum= cut_nodes_flow_sum+num

  flow_change = compute_total_flow(g_pruned)/compute_total_flow(G)  #find nodes, create penalty for missed connections sum of flow lost

  ##for all the people who are cut from network find the original summed avg travel time
  new_commute_time = compute_avg_time(g_pruned)*(p_list/o_list) +compute_avg_commute_time(G, list(nodes_not_connected), target_node, avg_bike_speed=AVG_BIKE_SPEED)*NON_BIKE_PATH_PENALTY*(d_list/o_list)

  time_change =  new_commute_time/compute_avg_time(G)

  return flow_change,time_change

def error_calc(ev,av):
  return 100*(abs((ev - av)/ev))

def reward(G,selected_rows,aggregated_flows,target_node):
  flow =compute_total_flow(G)
  time = compute_avg_time(G)
  cost = compute_total_cost(G)
  flow_r, time_r = compute_robustness(G,target_node)

  # min of time-> hub and spoke
  edges = hub_and_spoke_heuristic(selected_rows,target_node)
  G_hs = networkx_installization(selected_rows, filtered_flows,edges)
  #flow_max = compute_total_flow(G_hs)
  time_min = compute_avg_time(G_hs) # 0.070752
  #print(time_min)

  # min of cost and max of flow -> minimum spanning tree
  edges = mst_heuristic(selected_rows)
  G_mst = networkx_installization(selected_rows, filtered_flows,edges)
  cost_min = compute_total_cost(G_mst) #88402907.53571081 # ##8.840291e+07
  #print(cost_min)

  # max robustnes means min(flow_r) and min(time_t)
  flow_max = 285323 #compute_total_flow(G_mst) #8.840291e+07
  robustness_flow_max = 1
  robustness_time_min= 1

  weighted_error = weights[0]*error_calc(flow_max,flow) - weights[1]*error_calc(time_min,time)- weights[2]*error_calc(cost_min,cost) +   weights[3]*error_calc(robustness_flow_max,flow_r)-weights[4]*error_calc(robustness_time_min,time_r)

  # summed percent error times waitage
  return  weighted_error


# In[174]:


import numpy as np

def _normalize_Z(Z: float, Z_min: float, Z_max: float) -> float:
    """
    Normalize a scalar Z into [0, 1] using Z_min, Z_max as in eq. (5).
    If Z_max == Z_min, returns 0.0 to avoid division by zero.
    Clamps to [0, 1].
    """
    if Z_max <= Z_min:
        return 0.0  # degenerate case; "no variation" in this metric

    z_tilde = (Z - Z_min) / (Z_max - Z_min)
    # Clip to [0, 1] as described in the PDF
    return float(np.clip(z_tilde, 0.0, 1.0))


def compute_J_obj(
    gm,
    w,
    *,
    F_min: float,
    F_max: float,
    T_min: float,
    T_max: float,
    C_min: float,
    C_max: float,
) -> float:
    """
    Compute J_obj(G; w) = w_F * F̃(G) - w_T * T̃(G) - w_C * C̃(G)
    for the CURRENT ACTIVE GRAPH inside a GraphMonitor.

    Parameters
    ----------
    gm : GraphMonitor
        GraphMonitor instance. We use gm.get_active_graph()
        to obtain the subgraph G_t = (V, E_t).
    w : array-like of shape (3,)
        Preference weights (w_F, w_T, w_C) on the probability simplex.
        We assume:
          w[0] = w_F (flow weight)
          w[1] = w_T (travel-time weight)
          w[2] = w_C (cost weight)
    F_min, F_max : float
        Normalization bounds for the flow metric F(G).
    T_min, T_max : float
        Normalization bounds for the travel-time metric T(G).
    C_min, C_max : float
        Normalization bounds for the cost metric C(G).

    Returns
    -------
    J : float
        Scalarized objective J_obj(G; w).
    """
    # Ensure w is a NumPy array
    w = np.asarray(w, dtype=float)
    assert w.shape[0] == 3, "w must have length 3: (w_F, w_T, w_C)"

    # 1. Get the current active graph G_t
    G_active = gm.get_active_graph()

    # 2. Compute raw objective metrics using your existing functions
    F_val = compute_total_flow(G_active)   # flow
    T_val = compute_avg_time(G_active)     # average travel time
    C_val = compute_total_cost(G_active)   # total cost

    # 3. Normalize each metric to [0, 1]
    F_tilde = _normalize_Z(F_val, F_min, F_max)
    T_tilde = _normalize_Z(T_val, T_min, T_max)
    C_tilde = _normalize_Z(C_val, C_min, C_max)

    # 4. Combine using the scalarization from eq. (4)
    w_F, w_T, w_C = w
    J = w_F * F_tilde - w_T * T_tilde - w_C * C_tilde

    return float(J)


# ## 3.2 F_max, min, T_max, min through Heurestics

# In[233]:


heuristic_list = [
    triangulation_heurstic(selected_rows),
    mst_heuristic(selected_rows),
    hub_and_spoke_heuristic(selected_rows, target_node),
    tree_heuristic(selected_rows, 5, target_node),
    tree_knitting(selected_rows, target_node),
]

nx_map = [networkx_installization(selected_rows, filtered_flows, x) for x in heuristic_list]

compare_df = pd.DataFrame(columns=["heuristic", "flow", "time", "cost", "flow_robustness", "time_robustness"])
heuristics_name = ["trangulation", "mst", "hub and spoke", "tree", "tree knitting"]

dict_list = []
target_node = 7042

for i in range(len(nx_map)):
    G = nx_map[i]
    flow_r, time_r = compute_robustness(G, target_node)

    dict1 = {
        "heuristic": heuristics_name[i],
        "flow": compute_total_flow(G),
        "time": compute_avg_time(G),
        "cost": compute_total_cost(G),
        "flow_robustness": flow_r,
        "time_robustness": time_r,
    }
    dict_list.append(dict1)

new_df = pd.DataFrame.from_dict(dict_list)

# Extra metric
new_df["flow_over_cost"] = new_df["flow"] / new_df["cost"]

# ---------------------------------------------------
# Compute global min/max for F, T, C across heuristics
# ---------------------------------------------------
F_min = new_df["flow"].min()
F_max = new_df["flow"].max()

T_min = new_df["time"].min()
T_max = new_df["time"].max()

C_min = new_df["cost"].min()
C_max = new_df["cost"].max()

# ---------------------------------------------------
# Append summary rows at the end of the dataframe
# ---------------------------------------------------
summary_rows = [
    {
        "heuristic": "GLOBAL_MIN",
        "flow": F_min,
        "time": T_min,
        "cost": C_min,
        "flow_robustness": np.nan,
        "time_robustness": np.nan,
        "flow_over_cost": F_min / C_min if C_min != 0 else np.nan,
    },
    {
        "heuristic": "GLOBAL_MAX",
        "flow": F_max,
        "time": T_max,
        "cost": C_max,
        "flow_robustness": np.nan,
        "time_robustness": np.nan,
        "flow_over_cost": F_max / C_max if C_max != 0 else np.nan,
    },
]

new_df = pd.concat([new_df, pd.DataFrame(summary_rows)], ignore_index=True)

# Print dataframe + bounds
print(new_df)

print("\nGlobal bounds from heuristics:")
print(f"F_min = {F_min:.4f}, F_max = {F_max:.4f}")
print(f"T_min = {T_min:.4f}, T_max = {T_max:.4f}")
print(f"C_min = {C_min:.4f}, C_max = {C_max:.4f}")


# In[235]:


# Saving the above results in a dictionary for later use
FTC_vals_heuristics = {
    "F_min": F_min,
    "F_max": F_max,
    "T_min": T_min,
    "T_max": T_max,
    "C_min": C_min,
    "C_max": C_max,
}  


# In[236]:


FTC_vals_heuristics["F_max"]


# # 4. RL Setup
# 
# All the above functions are imported to the class defined below for ease of organization while implementing RL

# ## 4.1 Graph Class
# 
# For Monitoring Graph specific values, costs and visualization functions

# In[255]:


## Defining Graph as a Class with Necessary Methods:

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Hashable, Iterable, Optional, Tuple, Dict, Set

import math
import networkx as nx

Node = Hashable
Edge = Tuple[Node, Node]


@dataclass
class GraphMonitor:
    """
    A thin wrapper around a NetworkX graph that tracks:
      - nodes, edges, and ALL edge attributes from the dataset
      - which edges are currently "on" (active) vs "off" (pruned)
      - connectivity (single-component check)
      - visualization via existing functions: map_function, folium_map, networkx_check

    The underlying graph (self.base_graph) contains ALL candidate edges (e.g., E_tri).
    We mark edges with an 'active' flag instead of deleting them, so that RL can
    easily turn edges on/off during training.
    """

    # Arguments to pass
    edges: list[Edge]
    selected_rows: Any               # e.g. Pandas DataFrame
    filtered_flows: Any              # whatever type you use for flows
    name: str = "triangulated_graph"

    # ---- NEW: dynamic normalization bounds for F, T, C ----
    F_min: float = FTC_vals_heuristics["F_min"]
    F_max: float = FTC_vals_heuristics["F_max"]
    T_min: float = FTC_vals_heuristics["T_min"]
    T_max: float = FTC_vals_heuristics["T_max"]
    C_min: float = FTC_vals_heuristics["C_min"]
    C_max: float = FTC_vals_heuristics["C_max"]

    def __post_init__(self) -> None:
        """
        1) Build the base NetworkX graph using your existing function:
               G = networkx_installization(selected_rows, filtered_flows, edges)
        2) Attach it as self.base_graph
        3) Ensure 'active' attribute on all edges
        4) Build fixed edge index for RL (edge_list, edge_to_idx)
        """
        # --- 1. Build base_graph exactly as you did outside before ---
        self.base_graph: nx.Graph = networkx_installization(
            self.selected_rows,
            self.filtered_flows,
            self.edges,
        )

        # --- 2. Ensure 'active' flag exists on every edge ---
        for u, v, data in self.base_graph.edges(data=True):
            data.setdefault("active", True)

        # --- 3. Build fixed edge index for RL / debugging ---
        self.build_edge_index()

    # ------------------------------------------------------------------
    # Basic accessors
    # ------------------------------------------------------------------
    @property
    def nodes(self):
        """Return a NodeView over all nodes (with attributes) in the base graph."""
        return self.base_graph.nodes

    @property
    def edges_view(self):
        return self.base_graph.edges

    def get_edge_data(self, u: Node, v: Node) -> Dict[str, Any]:
        """Return the attribute dict for edge (u, v) in the base graph."""
        return self.base_graph[u][v]
    
    
    # ------------------------------------------------------------------
    # Edge indexing (for RL action space + debug printing)
    # ------------------------------------------------------------------
    def build_edge_index(self) -> None:
        """
        Fix an ordering over ALL base edges (E_tri) so actions can refer
        to them by integer index: 0..n_edges-1.
        """
        self.edge_list: list[Edge] = []
        self.edge_to_idx: dict[Edge, int] = {}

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
        """Map an integer action index to an edge (u, v)."""
        return self.edge_list[action_idx]

    def action_from_edge(self, u: Node, v: Node) -> int:
        """Map an edge (u, v) to its corresponding action index."""
        if not self.base_graph.is_directed() and u > v:
            u, v = v, u
        return self.edge_to_idx[(u, v)]
    

    # ------------------------------------------------------------------
    # Active subgraph (Et ⊆ E_tri)
    # ------------------------------------------------------------------
    def get_active_edges(self) -> Set[Edge]:
        """Return the set of currently active edges Et."""
        active_edges: Set[Edge] = set()
        for u, v, data in self.base_graph.edges(data=True):
            if data.get("active", True):
                if not self.base_graph.is_directed() and u > v:
                    active_edges.add((v, u))
                else:
                    active_edges.add((u, v))
        return active_edges

    def get_active_graph(self) -> nx.Graph:
        """
        Return a NetworkX graph representing the current active subgraph G_t = (V, E_t).
        Nodes are copied with attributes; only edges with active=True are kept.
        """
        active_edges = [
            (u, v) for (u, v) in self.base_graph.edges
            if self.base_graph[u][v].get("active", True)
        ]
        G_active = self.base_graph.edge_subgraph(active_edges).copy()
        for n, data in self.base_graph.nodes(data=True):
            if n not in G_active:
                G_active.add_node(n, **data)
        return G_active


    #----------------------------------------------------------------------
    #    Cost Function Calculation
    #----------------------------------------------------------------------
    def update_bounds(self, F_val: float, T_val: float, C_val: float) -> None:
        """
        Update internal F/T/C min-max bounds given new measurements.
        Monotone expansion only: F_min non-increasing, F_max non-decreasing, etc.
        """
        self.F_min = min(self.F_min, F_val)
        self.F_max = max(self.F_max, F_val)

        self.T_min = min(self.T_min, T_val)
        self.T_max = max(self.T_max, T_val)

        self.C_min = min(self.C_min, C_val)
        self.C_max = max(self.C_max, C_val)

    def get_bounds(self) -> Dict[str, float]:
        """
        Return current F/T/C bounds as a dictionary.
        """
        return {
            "F_min": self.F_min,
            "F_max": self.F_max,
            "T_min": self.T_min,
            "T_max": self.T_max,
            "C_min": self.C_min,
            "C_max": self.C_max,
        }
    
    def compute_metrics(self, w, **J_kwargs):
        """
        Compute J_obj, F, T, C for the CURRENT ACTIVE GRAPH G_t.

        Parameters
        ----------
        w : array-like of shape (3,)
            Preference weights (w_F, w_T, w_C).
        **J_kwargs :
            Extra arguments for compute_J_obj, e.g.
            F_min, F_max, T_min, T_max, C_min, C_max, etc.
       
        
        NOW ALSO:
          - Updates self.F_min/F_max/T_min/T_max/C_min/C_max dynamically.
          - Uses the UPDATED bounds in compute_J_obj().
        """
        # Active subgraph
        G_active = self.get_active_graph()

        # Raw metrics
        F_val = compute_total_flow(G_active)  # already defined in previous cells
        T_val = compute_avg_time(G_active)
        C_val = compute_total_cost(G_active)

        # --- NEW: update bounds (F_max, min, ...) BEFORE computing J ---
        self.update_bounds(F_val, T_val, C_val)

        # Build kwargs for J, ensuring dynamic bounds override any external ones
        bounds_kwargs = {
            "F_min": self.F_min,
            "F_max": self.F_max,
            "T_min": self.T_min,
            "T_max": self.T_max,
            "C_min": self.C_min,
            "C_max": self.C_max,
        }
        # External J_kwargs may contain other things (e.g. OD set P);
        # we let our dynamic bounds override any F_min/F_max/etc passed in.
        merged_kwargs = {**J_kwargs, **bounds_kwargs}

        # Scalarized objective
        J_val = compute_J_obj(self, w, **merged_kwargs)

        return J_val, F_val, T_val, C_val



    # ------------------------------------------------------------------
    # Edge on/off (activation / deactivation)
    # ------------------------------------------------------------------
    def set_edge_active(self, u: Node, v: Node, active: bool = True) -> None:
        """
        Set the 'active' flag for edge (u, v). Does NOT delete the edge.
        """
        if not self.base_graph.has_edge(u, v):
            # For undirected graphs, try reversed order
            if not self.base_graph.is_directed() and self.base_graph.has_edge(v, u):
                u, v = v, u
            else:
                raise KeyError(f"Edge ({u}, {v}) not found in base graph '{self.name}'.")
        self.base_graph[u][v]["active"] = active
        

    def turn_off_edge(self, u: Node, v: Node, check_connected: bool = True) -> None:
        """
        Deactivate an edge. Optionally enforce the single-component constraint.

        If check_connected=True and turning this edge off would disconnect the graph,
        a ValueError is raised.
        """
        # Temporarily deactivate
        self.set_edge_active(u, v, active=False)

        if check_connected:
            if not self.is_connected():
                # Roll back and complain
                self.set_edge_active(u, v, active=True)
                raise ValueError(
                    f"Deactivating edge ({u}, {v}) would make graph '{self.name}' "
                    f"disconnected (more than 1 component)."
                )

    def turn_on_edge(self, u: Node, v: Node) -> None:
        """Reactivate an edge (set active=True)."""
        self.set_edge_active(u, v, active=True)

    def set_active_edges(self, edges_to_keep: Iterable[Edge]) -> None:
        """
        Convenience method: given a set/list of edges E_t, mark exactly those as active.
        All other edges in E_tri become inactive.
        """
        edges_to_keep = set(
            (min(u, v), max(u, v)) if not self.base_graph.is_directed() else (u, v)
            for (u, v) in edges_to_keep
        )
        for u, v in self.base_graph.edges:
            key = (min(u, v), max(u, v)) if not self.base_graph.is_directed() else (u, v)
            self.base_graph[u][v]["active"] = (key in edges_to_keep)

    def print_active_edges(self, max_edges: int | None = 50) -> None:
        """
        Print ACTIVE edges from GraphMonitor in terms of:
        - action index (edge index in gm.edge_list)
        - node IDs
        - Python types of the node IDs
        """
        # Active edges as a set for fast membership
        active_edges = set(self.get_active_edges())

        total_active = len(active_edges)
        print(f"Total active edges: {total_active}")
        print("Showing up to", max_edges, "edges:\n")

        printed = 0
        # Iterate in the fixed edge_list order so indices match RL actions
        for idx, (u, v) in enumerate(self.edge_list):
            if (u, v) not in active_edges:
                continue

            if max_edges is not None and printed >= max_edges:
                print("... (truncated)")
                break

            print(
                f"{idx:3d}: {u!r} ({type(u).__name__})  --  "
                f"{v!r} ({type(v).__name__})"
            )
            printed += 1
    # ------------------------------------------------------------------
    # Connectivity / components
    # ------------------------------------------------------------------
    def is_connected(self) -> bool:
        """
        Return True if the active subgraph G_t has exactly one connected component.
        """
        G_active = self.get_active_graph()
        # Empty graph is considered disconnected for our purposes
        if G_active.number_of_nodes() == 0:
            return False
        if isinstance(G_active, (nx.DiGraph, nx.MultiDiGraph)):
            return nx.is_weakly_connected(G_active)  # or strongly if you prefer
        else:
            return nx.is_connected(G_active)

    def num_components(self) -> int:
        """
        Return the number of connected components κ(G_t) of the active graph.
        """
        G_active = self.get_active_graph()
        if G_active.number_of_nodes() == 0:
            return 0
        if isinstance(G_active, (nx.DiGraph, nx.MultiDiGraph)):
            return nx.number_weakly_connected_components(G_active)
        else:
            return nx.number_connected_components(G_active)

    def assert_single_component(self) -> None:
        """
        Raise a RuntimeError if the active graph does NOT have exactly one connected component.
        """
        kappa = self.num_components()
        if kappa != 1:
            raise RuntimeError(
                f"Graph '{self.name}' must have exactly 1 connected component, "
                f"but has {kappa}."
            )

    # ------------------------------------------------------------------
    #  Valid Edges for Removal:Non-bridge edges
    # ------------------------------------------------------------------
    def bridges(self) -> Set[Edge]:
        """
        Return the set Br(G_t) of bridges in the active graph.
        Removing any of these would increase κ(G_t).
        """
        G_active = self.get_active_graph()
        if G_active.is_directed():
            # NetworkX bridges works only for undirected; adapt if you use directed graphs.
            raise NotImplementedError("Bridge detection is implemented for undirected graphs only.")
        return set(nx.bridges(G_active))

    def valid_removals(self) -> Set[Edge]:
        """
        Return the set R(s_t) = E_t \ Br(G_t) of valid edges for removal
        that keep the graph connected (kappa == 1). This directly matches
        R(st) = E_t \\ Br(G_t) in your writeup.
        """
        active_edges = self.get_active_edges()
        return active_edges.difference(self.bridges())
    

    def print_valid_removals(self, max_edges: int | None = 50) -> None:
        """
        Print edges in R(s_t) = E_t \\ Br(G_t), i.e., active edges that are safe
        to remove without disconnecting the graph, using:
        - action index (edge index in self.edge_list)
        - node IDs
        - Python types of the node IDs
        """
        valid_edges = set(self.valid_removals())

        total_valid = len(valid_edges)
        print(f"Total removable edges: {total_valid}")
        print("Showing up to", max_edges, "edges:\n")

        printed = 0
        for idx, (u, v) in enumerate(self.edge_list):
            if (u, v) not in valid_edges:
                continue

            if max_edges is not None and printed >= max_edges:
                print("... (truncated)")
                break

            print(
                f"{idx:3d}: {u!r} ({type(u).__name__})  --  "
                f"{v!r} ({type(v).__name__})"
            )
            printed += 1

    def print_not_valid_for_removal(self, max_edges: int | None = 50) -> None:
        """
        Print edges that are NOT valid for removal, i.e. the bridges Br(G_t) of
        the current ACTIVE graph, with:

        - action index (edge index in self.edge_list)
        - node IDs
        - Python types of the node IDs

        These are exactly the edges that would disconnect the graph if removed.
        """
        # self.bridges() should return a set of edge tuples in the ACTIVE graph
        bridge_edges = set(self.bridges())

        total_bridges = len(bridge_edges)
        print(f"Total NON-removable edges (bridges): {total_bridges}")
        print("Showing up to", max_edges, "edges:\n")

        printed = 0
        for idx, (u, v) in enumerate(self.edge_list):
            # Only print if this edge is currently a bridge in the active graph
            if (u, v) not in bridge_edges:
                continue

            if max_edges is not None and printed >= max_edges:
                print("... (truncated)")
                break

            print(
                f"{idx:3d}: {u!r} ({type(u).__name__})  --  "
                f"{v!r} ({type(v).__name__})"
            )
            printed += 1


    # ------------------------------------------------------------------
    # Visualization methods – now hardcoded to use global map_function, etc.
    # ------------------------------------------------------------------
    def show_map(self, target_node, **kwargs):
        """
        Equivalent to:
            map_function(selected_rows, edges, target_node)
        but using ONLY currently active edges.
        """
        active_edges = list(self.get_active_edges())
        return map_function(self.selected_rows, active_edges, target_node, **kwargs)

    def show_folium(self, target_node, target_node_coordinates, **kwargs):
        """
        Equivalent to:
            folium_map(edges, target_node, target_node_coordinates)
        using active edges.
        """
        active_edges = list(self.get_active_edges())
        return folium_map(active_edges, target_node, target_node_coordinates, **kwargs)

    def run_networkx_check(self, active_only: bool = True, **kwargs):
        """
        Equivalent to:
            networkx_check(G)
        Run on the active subgraph (default) or full base_graph.
        """
        G_to_check = self.get_active_graph() if active_only else self.base_graph
        return networkx_check(G_to_check, **kwargs)


# In[ ]:


# 1) Build triangulation edges from the data
edges = triangulation_heurstic(selected_rows)  # list of (node_i, node_j)

# 2) Build a GraphMonitor – it will internally call networkx_installization(...)
gm = GraphMonitor(
    edges=edges,
    selected_rows=selected_rows,
    filtered_flows=filtered_flows,
    name="triangulated_graph",
)

# 3) Optional: sanity check
gm.assert_single_component()

# 4) Visualize
gm.show_map(target_node=target_node)

gm.run_networkx_check(active_only=True)


# In[ ]:


gm.show_folium(
    target_node=target_node,
    target_node_coordinates=target_node_coordinates,
)


# In[118]:


gm.print_valid_removals(max_edges=10)


# In[119]:


gm.print_not_valid_for_removal(max_edges=10)


# ### Removing Edges Try

# In[120]:


G_active = gm.get_active_graph()


# In[121]:


G_active.has_edge(7001, 7004)  


# In[122]:


G_active.has_edge(7004, 7001)  


# No issue with directed, undirected. Symmetrical

# In[123]:


# Removing an edge
# -------------------------------------------
# 1) Choose an edge to remove
# -------------------------------------------

# Option A: manually specify the edge you want to remove
edge_to_remove = ( 7057, 7100)   # replace with actual node IDs from your graph

# OR Option B: automatically pick a valid removable edge (one that won’t disconnect the graph)
# valid_edges = gm.valid_removals()
# if not valid_edges:
#     raise RuntimeError("No removable edges left that keep the graph connected.")
# edge_to_remove = next(iter(valid_edges))   # pick one arbitrarily

u, v = edge_to_remove

print(f"Trying to remove edge: {u} -- {v}")

# Remove Edge with Connectivity Check
# -------------------------------------------
# 2) Remove the edge (with connectivity protection)
# -------------------------------------------

try:
    # check_connected=True means: if removing this edge disconnects the graph,
    # GraphMonitor will raise an error AND revert the change.
    gm.turn_off_edge(u, v, check_connected=True)
    print(f"Edge {u} -- {v} successfully removed (deactivated).")
except ValueError as e:
    print("Could not remove edge:", e)

# Optionally, enforce/verify that the graph is still a single component
gm.assert_single_component()

# -------------------------------------------
# 3) Display the resulting graph
# -------------------------------------------

# Map view using your existing map_function (via GraphMonitor)
gm.show_map(target_node=target_node)

# Folium map view if you want an interactive map
gm.show_folium(
    target_node=target_node,
    target_node_coordinates=target_node_coordinates,
)

# (Optional) Run your networkx check on the active graph
gm.run_networkx_check(active_only=True)


# In[125]:


G_active = gm.get_active_graph()
G_active.has_edge(7100, 7057)


# In[126]:


# Activating that edge again
gm.turn_on_edge(7100, 7057)

G_active = gm.get_active_graph()
G_active.has_edge(7100, 7057)


# #### Fail to Remove Edges That break Connectivity

# In[127]:


gm.print_active_edges(max_edges=20)


# In[128]:


# Edges to remove
edges_to_remove = [(7001, 7002),
                    (7001, 7464),
                    (7001, 7004),
                    (7001, 7007),
                    # second bride creation
                    (7004, 7002),
                    (7002, 7006),
                    (7002, 7060),
                    (7002, 7024),
                    (7002, 7014),
                    (7002, 7004),
                    (7244, 7028),
                    # third bridge creation
                   (7028, 7247),
                   (7247, 7248),
                   (7248, 7246),
                   (7246, 7252),
                (7246, 7251)

] 

for u, v in edges_to_remove:
    print(f"Trying to remove edge: {u} -- {v}")
    try:
        gm.turn_off_edge(u, v, check_connected=True)
        print(f"Edge {u} -- {v} successfully removed (deactivated).")
    except ValueError as e:
        # prints the Error Message if Graph to become disconnected
        print("\n\n\tERROR!!!\nCould not remove edge:\n", e)


# In[129]:


gm.show_map(target_node=target_node)


# As we see, it Stopped itself removing edge `(7246, 7251)` because that edge is a bridge and removing it would disconnect those nodes an it would no longer be single component

# In[130]:


gm.print_valid_removals(max_edges=20)


# The first 10 edges are no longer eligible for removal (as they would break connectivity constraint). Hence the edges displayed are from index 10 afterwards

# In[131]:


gm.print_not_valid_for_removal(max_edges=10)


# Edge index correctly working showing valid and non-valid edges for with original index

# In[132]:


gm.assert_single_component()
# Still single component if No error here
# we prevented disconnection


# In[133]:


#gm.show_folium(target_node=target_node,
               #target_node_coordinates=target_node_coordinates)


# Initialize Graph Again for downstream tasks

# In[135]:


# 1) Build triangulation edges from the data
edges = triangulation_heurstic(selected_rows)  # list of (node_i, node_j)

# 2) Build a GraphMonitor – it will internally call networkx_installization(...)
gm = GraphMonitor(
    edges=edges,
    selected_rows=selected_rows,
    filtered_flows=filtered_flows,
    name="triangulated_graph",
)

# 3) Optional: sanity check
gm.assert_single_component()

# 4) Visualize
gm.show_map(target_node=target_node)

gm.run_networkx_check(active_only=True)


# In[136]:


gm.print_not_valid_for_removal(max_edges=10)


# ### Optimization Try with Graph Class

# In[ ]:


# Example: compute normalization stats once using the triangulated graph
G_tri = gm.base_graph  # or your original triangulated graph

F_tri = compute_total_flow(G_tri)
T_tri = compute_avg_time(G_tri)
C_tri = compute_total_cost(G_tri)

# For now, you might choose simple ranges like:
F_min, F_max = 0.0, FTC_vals_heuristics["F_max"]      # or something richer if you have more baselines
T_min, T_max = 0.0, FTC_vals_heuristics["T_max"]
C_min, C_max = 0.0, FTC_vals_heuristics["C_max"]

# Then in your GraphPruningEnv constructor:
env = GraphPruningEnv(
    gm_template=gm,
    w=np.array([0.7, 0.2, 0.1]),
    reward_mode="dense",
    max_steps=200,
    alpha=1.0,
    eta=0.01,
    F_min=F_min, F_max=F_max,
    T_min=T_min, T_max=T_max,
    C_min=C_min, C_max=C_max,
)


# ## 4.2 RL Environment
# 
# RL environment Class `GraphPruningEnv()` defines rewards, state values, step, termination conditions, etc associated with the RL framework. It works in composition with the Graph Class `GraphMonitor()` that would monitor graph specific properties like active edges, total costs etc

# In[256]:


import copy
import numpy as np
from typing import Sequence

class GraphPruningEnv:
    """
    RL environment for graph pruning, implementing the MDP from the write-up.

    - State: encoded view of current partially pruned graph (G_t).
    - Action: either an edge index (0..n_edges-1) to remove, or STOP (n_edges).
    - Reward: either sparse terminal or dense potential-based shaping.

    This class *contains* a GraphMonitor, it does not inherit from it.
    """

    def __init__(
        self,
        gm_template: GraphMonitor,
        w: np.ndarray,
        reward_mode: str = "dense",  # "dense" or "sparse"
        max_steps: int | None = 400, # maximum step length 400 if not specified
        alpha: float = 1.0,          # scale for potential difference
        eta: float = 0.0,            # per-removal penalty
        **J_kwargs,                  # extra args for compute_J_obj (Z_min/Z_max, OD set P, etc.)
    ):
        # Keep a template GraphMonitor for reset (triangulated start)
        self.gm_template = gm_template
        # Make sure it has a fixed edge index
        if not hasattr(self.gm_template, "edge_list"):
            self.gm_template.build_edge_index()

        self.w = np.asarray(w, dtype=float)
        self.reward_mode = reward_mode
        self.max_steps = max_steps
        self.alpha = alpha
        self.eta = eta
        self.J_kwargs = J_kwargs

        # Fixed action indexing: 0..n_edges-1 = edges, n_edges = STOP
        self.n_edges = len(self.gm_template.edge_list)
        self.stop_action = self.n_edges

        # Internal state
        self.gm: GraphMonitor | None = None
        self.t: int = 0
        self.J_curr: float = 0.0

    # --------------------------
    # Helper: encode observation
    # --------------------------
    def _make_obs(self) -> dict:
        """
        For now, observation is:
          - active_mask: binary vector over all edges (1 = active in E_t, 0 = inactive)
          - valid_mask:  binary vector over all edges (1 = in R(s_t), 0 = not removable)
        You can add more features later (edge lengths, node demand, etc.)
        """
        active_edges = self.gm.get_active_edges()
        valid_edges = self.gm.valid_removals()

        active_mask = np.zeros(self.n_edges, dtype=np.int8)
        valid_mask = np.zeros(self.n_edges, dtype=np.int8)

        active_edges_set = set(active_edges)
        valid_edges_set = set(valid_edges)

        for idx, e in enumerate(self.gm.edge_list):
            if e in active_edges_set:
                active_mask[idx] = 1
            if e in valid_edges_set:
                valid_mask[idx] = 1

        return {
            "active_mask": active_mask,
            "valid_mask": valid_mask,
            # you could add more: "J_obj": self.J_curr, etc.
        }

    # --------------------------
    # reset(): start new episode
    # --------------------------
    def reset(self, w: np.ndarray | None = None):
        """
        Start a new episode from the triangulated graph.
        Optionally override w for this episode (preference-conditioned RL).
        """
        self.gm = copy.deepcopy(self.gm_template)

        if w is not None:
            self.w = np.asarray(w, dtype=float)

        self.t = 0

        # --- Use GraphMonitor helper ---
        J0, F0, T0, C0 = self.gm.compute_metrics(self.w, **self.J_kwargs)
        self.J_curr = J0

        obs = self._make_obs()
        info = {
            "J_obj": J0,
            "F": F0,
            "T": T0,
            "C": C0,
        }
        return obs, info

    # --------------------------
    # step(): apply action
    # --------------------------
    def step(self, action: int):
        """
        Take one RL step:

        Returns
        -------
        obs : dict
            Current observation after applying the action.
        reward : float
            Scalar reward from this transition.
        done : bool
            True if the episode has terminated, False otherwise.
        info : dict
                More explained later
        """
        assert self.gm is not None, "Call reset() before step()."

        # -----------------------------
        # Initialize info with defaults
        # -----------------------------
        info = {
            "J_obj": None,                 # will be filled before returning
            "F": None,                     # Flow metric
            "T": None,                     # Travel-time metric
            "C": None,                     # Monetary Cost metric
            "Termination_Criteria": None,  # filled only when done=True
            "step": self.t,                # current step index BEFORE applying action
            "removed_edge": None,          # (u, v) if an edge is removed
            "invalid_action": False,       # True if action is invalid
            "stopped": False,              # True if STOP was chosen
            "no_valid_removals": False,    # True if graph became a tree
            "truncated_max_steps": False,  # True if max_steps cutoff triggered
        }
        # Explained
        """
        info : dict
                    Diagnostic information. Keys:

            - "J_obj": float
                Current scalarized objective J_obj(s_t; w) after this step.
            - "Termination_Criteria": str | None
                One of:
                  * "STOP"
                  * f"Max Steps = {self.max_steps}"
                  * "No Valid Edge Removals Remaining"
                  * None (if the episode is not yet terminated)
            - "step": int
                Current time step index t (after applying the action).
            - "removed_edge": tuple | None
                The edge (u, v) removed by this action, or None if no edge
                was removed (STOP or invalid action).
            - "invalid_action": bool
                True if the action was invalid (out of range or not in R(s_t)).
            - "stopped": bool
                True if the STOP action was chosen.
            - "no_valid_removals": bool
                True if the episode ended because there were no removable edges.
            - "truncated_max_steps": bool
                True if the episode ended because max_steps was reached.
        
        """

        done = False

        # -----------------------------
        # 1) STOP action
        # -----------------------------
        if action == self.stop_action:
           # Metrics for current state
            J_now, F_val, T_val, C_val = self.gm.compute_metrics(self.w, **self.J_kwargs)
            self.J_curr = J_now

            # In Sparse mode: Terminal Reward is J_obj(s_T)
            if self.reward_mode == "sparse":
                reward = float(self.J_curr)
            else:
                reward = 0.0

            info["stopped"] = True
            info["Termination_Criteria"] = "STOP"
            done = True

            obs = self._make_obs()

            info["J_obj"] = J_now
            info["F"] = F_val
            info["T"] = T_val
            info["C"] = C_val

            return obs, reward, done, info

        # -----------------------------
        # 2) Safety Checks Before Edge Removal
        #-----------------------------

        # Environment will terminate if invalid action given by mistake

        # Additional Safety Check from Environment
        # (can remove if Only valid actions are input into this method)

        # 2-a) Invalid Action
        if not (0 <= action < self.n_edges):
            info["invalid_action"] = True
            done = True
            reward = -1.0

            obs = self._make_obs()
            info["J_obj"] = self.J_curr  # J does not change
            # You can leave Termination_Criteria as None or give a custom label:
            info["Termination_Criteria"] = "Invalid Action"
            return obs, reward, done, info


        #---------------------------------------
        #   WARNING!!!: DONT Remove This Part
        #-----------------------------------------

        # Map action index to edge
        e = self.gm.edge_from_action(action)
        valid_edges = self.gm.valid_removals()

        #-----------------------------------------


        #---------------------------------------------------
        # May remove this part below
        # Additional Safety check from Environment
        # (can remove if you are only selecting valid edges only)

        # 2-b) Invalid Edge (Bridge or Inactive Edge)
        if e not in valid_edges:
            info["invalid_action"] = True
            done = True
            reward = -1.0

            obs = self._make_obs()
            info["J_obj"] = self.J_curr  # unchanged
            info["Termination_Criteria"] = "Invalid Action"
            return obs, reward, done, info

        # You may remove Section 2 Entirely
        # This was just an extra safety check done by Environement
        # So Environment can Terminate if Invalid Action is Given
        #-------------------------------------------------

        # -----------------------------
        # 4) Apply Edge removal
        # -----------------------------
        # Apply removal (guaranteed to keep graph connected)
        self.gm.turn_off_edge(*e, check_connected=True)
        self.t += 1
        info["step"] = self.t
        info["removed_edge"] = e

        # --- Compute new J, F, T, C via GraphMonitor helper ---
        J_new, F_val, T_val, C_val = self.gm.compute_metrics(self.w, **self.J_kwargs)

        if self.reward_mode == "dense":
            # Potential-based shaping: r = α (J_new - J_curr) - η
            reward = self.alpha * (J_new - self.J_curr) - self.eta
        elif self.reward_mode == "sparse":
            reward = 0.0   # 0 step reward in sparse mode
        else:
            raise ValueError(f"Unknown reward_mode: {self.reward_mode}")

        self.J_curr = J_new


        # -----------------------------
        # 5) Check termination conditions
        # -----------------------------
        # 5a) No valid removals left (graph is a tree)
        if not self.gm.valid_removals():
            done = True
            info["no_valid_removals"] = True
            info["Termination_Criteria"] = "No Valid Edge Removals Remaining"

            if self.reward_mode == "sparse":
                reward = float(self.J_curr)

        # 5b) Max steps reached
        if (self.max_steps is not None) and (self.t >= self.max_steps):
            done = True
            info["truncated_max_steps"] = True
            info["Termination_Criteria"] = f"Max Steps = {self.max_steps}"

            if self.reward_mode == "sparse":
                reward = float(self.J_curr)

        # -----------------------------
        # 6) Build observation and finalize info
        # -----------------------------
        obs = self._make_obs()
        info["J_obj"] = J_new
        info["F"] = F_val
        info["T"] = T_val
        info["C"] = C_val
        return obs, float(reward), done, info


# How to call Returns for Training:

# In[ ]:


# rewards is a Python list of floats collected in the episode
G_np = env.compute_returns(rewards)
G = torch.tensor(G_np, dtype=torch.float32)


# ### Test with TD and Monte Carlo + Random Policy

# **Random Policy**

# Sanity Check with Random Policy

# In[203]:


import numpy as np

def random_policy(obs, stop_action: int, stop_prob: float = 0.001) -> int:
    """
    Random policy:
      - with probability stop_prob, choose STOP
      - otherwise pick a random valid removal action
      - if no valid removals left, forced STOP

    parameters
    ----------
    obs : dict
        Observation from the environment, containing "valid_mask".
    stop_action : int
        Integer index of the STOP action.

    stop_prob : float
        Probability of choosing STOP at each step.
        We can choose the stop probability to control episode lengths.
    """
    valid_idxs = np.where(obs["valid_mask"] == 1)[0]

    if len(valid_idxs) == 0:
        return stop_action

    if np.random.rand() < stop_prob:
        return stop_action

    return int(np.random.choice(valid_idxs))

def run_random_policy_episodes(
    env,
    n_episodes: int = 10,
    render_maps: bool = True,
    target_node=None,
    target_node_coordinates=None,
):
    """
    Run a few random-policy episodes and print final objective & components.
    Optionally show the final map.
    """
    final_Js = []
    final_infos = []

    for ep in range(n_episodes):
        obs, info = env.reset()
        done = False
        last_info = info

        while not done:
            action = random_policy(obs, env.stop_action)
            obs, reward, done, last_info = env.step(action)

        J_final = last_info.get("J_obj", None)
        final_Js.append(J_final)
        final_infos.append(last_info)

        print(f"Episode {ep}: final J = {J_final}")
        # If you store F/T/C in info, print them here too:
        print("  F =", last_info.get("F"), "T =", last_info.get("T"), "C =", last_info.get("C"))
        print("Temrination Criteria:", last_info.get("Termination_Criteria"))
        print("Steps taken:", last_info.get("step")) 

        if render_maps:
            # Show the final pruned graph for this episode
            env.gm.show_map(target_node=target_node)
            if target_node is not None and target_node_coordinates is not None:
                env.gm.show_folium(
                    target_node=target_node,
                    target_node_coordinates=target_node_coordinates,
                )

    return final_Js, final_infos


# In[204]:


# Single step with Random Policy (Sanity check)
obs, info = env.reset()
print("After reset: info =", info)

action = random_policy(obs, env.stop_action)
obs2, reward, done, info2 = env.step(action)
print("After 1 step: info =", info2)


# In[205]:


# Initializtion before any Sanity Checks

# Build gm and env first
edges = triangulation_heurstic(selected_rows)
gm = GraphMonitor(
    edges=edges,
    selected_rows=selected_rows,
    filtered_flows=filtered_flows,
)

# 2) Initial Optimization Setup

G_tri = gm.base_graph  # or your original triangulated graph

F_tri = compute_total_flow(G_tri)
T_tri = compute_avg_time(G_tri)
C_tri = compute_total_cost(G_tri)

# For now, you might choose simple ranges like:
F_min, F_max = 0.0, F_tri      # or something richer if you have more baselines
T_min, T_max = 0.0, T_tri
C_min, C_max = 0.0, C_tri

w = np.array([0.7, 0.2, 0.1])  # example preference
env = GraphPruningEnv(
    gm_template=gm,
    w=w,
    reward_mode="sparse",  # terminal J only
    max_steps=20000,
    F_min=F_min, F_max=F_max,
    T_min=T_min, T_max=T_max,
    C_min=C_min, C_max=C_max,
)


# In[206]:



# 1) Sanity Check: run a few random-policy episodes with map rendering
final_Js, infos = run_random_policy_episodes(
    env,
    n_episodes=5,
    render_maps=True,
    target_node=target_node,
    target_node_coordinates=target_node_coordinates,
)


# **TD (0) Evaluation**
# 
# 5. TD(0) evaluation of the random policy
# 
# Now a TD(0) version (online updates):

# In[198]:


def state_key_from_obs(obs) -> tuple:
    """
    Turn the binary active_mask into a hashable key for the value table.
    """
    return tuple(obs["active_mask"].tolist())


# In[160]:


def td0_evaluate_random_policy(
    env,
    n_episodes: int = 1000,
    gamma: float = 1.0,
    alpha: float = 0.1,
):
    """
    TD(0) policy evaluation for the random policy.
    Returns:
      V: dict mapping state_key -> estimated value
    """
    V = defaultdict(float)

    for ep in range(n_episodes):
        obs, info = env.reset()
        s_key = state_key_from_obs(obs)
        done = False

        while not done:
            action = random_policy(obs, env.stop_action)
            next_obs, reward, done, info = env.step(action)
            s_next = state_key_from_obs(next_obs)

            target = reward + (0.0 if done else gamma * V[s_next])
            V[s_key] += alpha * (target - V[s_key])

            obs = next_obs
            s_key = s_next

    return V


# **Monte Carlo**
# 
# 4. Monte Carlo evaluation of the random policy
# 
# This will:
# 
# Run multiple episodes under the random policy,
# 
# For each episode, compute the return 
# 𝐺
# 𝑡
#  (here gamma=1, terminal reward is final J),
# 
# Update a running average V[s] = E[G | s].

# In[161]:


from collections import defaultdict

def mc_evaluate_random_policy(
    env,
    n_episodes: int = 100,
    gamma: float = 1.0,
):
    """
    First-visit Monte Carlo policy evaluation for the random policy.
    Returns:
      V: dict mapping state_key -> estimated value
    """
    V = defaultdict(float)
    N = defaultdict(int)

    for ep in range(n_episodes):
        obs, info = env.reset()
        episode = []  # list of (state_key, reward)
        done = False

        while not done:
            s_key = state_key_from_obs(obs)
            action = random_policy(obs, env.stop_action)
            next_obs, reward, done, info = env.step(action)

            episode.append((s_key, reward))
            obs = next_obs

        # compute returns backward
        G = 0.0
        visited = set()

        for s_key, r in reversed(episode):
            G = gamma * G + r
            if s_key not in visited:
                visited.add(s_key)
                N[s_key] += 1
                V[s_key] += (G - V[s_key]) / N[s_key]

    return V


# **6. Sanity-check episodes + map visualization**
# 
# To actually see what happens with the random policy and check the J, F, T, C values:

# In[ ]:





# In[168]:


# Initializtion before TD and Monte Carlo

# Build gm and env first
edges = triangulation_heurstic(selected_rows)
gm = GraphMonitor(
    edges=edges,
    selected_rows=selected_rows,
    filtered_flows=filtered_flows,
)

# 2) Initial Optimization Setup

G_tri = gm.base_graph  # or your original triangulated graph

F_tri = compute_total_flow(G_tri)
T_tri = compute_avg_time(G_tri)
C_tri = compute_total_cost(G_tri)

# For now, you might choose simple ranges like:
F_min, F_max = 0.0, F_tri      # or something richer if you have more baselines
T_min, T_max = 0.0, T_tri
C_min, C_max = 0.0, C_tri

w = np.array([0.7, 0.2, 0.1])  # example preference
env = GraphPruningEnv(
    gm_template=gm,
    w=w,
    reward_mode="sparse",  # terminal J only
    max_steps=20000,
    F_min=F_min, F_max=F_max,
    T_min=T_min, T_max=T_max,
    C_min=C_min, C_max=C_max,
)


# In[ ]:





# In[ ]:



# 2) Monte Carlo and TD evaluation (no maps, just numbers)
V_mc = mc_evaluate_random_policy(env, n_episodes=1000)
#V_td = td0_evaluate_random_policy(env, n_episodes=1000, alpha=0.1)


# In[ ]:


# TD Sanity Check with maps
V_td = td0_evaluate_random_policy(env, n_episodes=1000, alpha=0.1)


# ### Test with Single Step Action

# In[144]:


# 1) Initialize GraphMonitor gm as before
# Use Triangulation heuristic to get initial edges
edges = triangulation_heurstic(selected_rows)

gm = GraphMonitor(
    edges=edges,
    selected_rows=selected_rows,
    filtered_flows=filtered_flows,
    name="triangulated_graph",
)

# 2) Initial Optimization Setup

G_tri = gm.base_graph  # or your original triangulated graph

F_tri = compute_total_flow(G_tri)
T_tri = compute_avg_time(G_tri)
C_tri = compute_total_cost(G_tri)

# For now, you might choose simple ranges like:
F_min, F_max = 0.0, F_tri      # or something richer if you have more baselines
T_min, T_max = 0.0, T_tri
C_min, C_max = 0.0, C_tri

# 2) Choose a preference vector w = (w_F, w_T, w_C)
w = np.array([0.7, 0.2, 0.1], dtype=float)  # e.g. "access-first" policy

# 3) Create the environment
env = GraphPruningEnv(
    gm_template=gm,
    w=w,
    reward_mode="dense",
    max_steps=200,
    alpha=1.0,
    eta=0.01,
    # J_kwargs = whatever your compute_J_obj needs:
    # Z_min=..., Z_max=..., P=..., D=Dij, etc.
    F_min=F_min, F_max=F_max,
    T_min=T_min, T_max=T_max,
    C_min=C_min, C_max=C_max,
)

# 4) Start an episode
obs, info = env.reset()
print("\nRL Starting\n")
print("Initial Observation:")
print("Initial J_obj:", info["J_obj"])
print("Active edges:", obs["active_mask"].sum())
print("\n")
# 5) Take a random valid action just to test
valid_idxs = np.where(obs["valid_mask"] == 1)[0]
random_edge_action = int(np.random.choice(valid_idxs))
obs, reward, done, info = env.step(random_edge_action)

print("After Transition:")
print("Action Done:", gm.edge_list[random_edge_action])
print("Reward from first removal:", reward)
print("New J_obj:", info["J_obj"])
print("Active edges:", obs["active_mask"].sum())
print("Done?", done)

# 6) Visualize the current graph via gm
env.gm.show_map(target_node=target_node)


# 
