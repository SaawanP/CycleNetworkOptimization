from gurobipy import Model, GRB, quicksum
import numpy as np
import json
from data import local_euclid
import pandas as pd
import networkx as nx
from collections import defaultdict

def solve_mufnd_gurobi(graph, hubs, logfile=None):
    N = list(graph.nodes())
    A = list(graph.edges())
    print(A)
    m = Model("MUFND")
    # m.Params.MIPGap = 0.01
    if logfile:
        m.Params.LogFile = logfile

    y = m.addVars(A, vtype=GRB.BINARY, name="y")  # y_ij ∈ {0,1}  (open arc)
    x = m.addVars(hubs, A, vtype=GRB.CONTINUOUS, lb=0.0, name="x")  # x^k_ij ≥ 0  (flow)
    K = [(f'SS{i}', hub, graph.nodes[f'SS{i}']['demand']) for i, hub in enumerate(hubs)]
    print(K)

    # Flow conservation
    for hub in hubs:
        for n in N:
            inflow = quicksum(x[hub, j,i] for (j,i) in A if i == n)
            outflow = quicksum(x[hub, i,j] for (i,j) in A if i == n)

            if n.startswith('SS'):
                m.addConstr(inflow - outflow == -1, name=f"flow_{n}_out")
            elif n == hub:
                m.addConstr(inflow - outflow == 1, name=f"flow_{hub}_in")
            else:
                m.addConstr(inflow - outflow == 0, name=f"flow_{hub}_{n}")

    for k, hub in enumerate(hubs):
        for i,j in A:
            # Flow is constrained to the edges that are used
            m.addConstr(x[hub,i,j] <= y[i,j], name=f"cap_{hub}_{i}_{j}")

            # Super Source edge constraints
            if i == f'SS{k}':
                m.addConstr(x[hub,i,j] == graph.edges[i, j]['optim_x'])
                m.addConstr(y[i, j] == 1)
            elif i.startswith('SS'): # this shouldn't happen
                m.addConstr(y[i, j] == 0)

    fixed_costs = {}
    routing_costs = {}
    for i, j in A:
        fixed_costs[(i, j)] = graph.edges[i, j]['fixed cost'] if not i.startswith('SS') else 0
        routing_costs[(i, j)] = graph.edges[i, j]['variable cost'] if not i.startswith('SS') else 0
    obj_fixed = quicksum(fixed_costs[(i, j)] * y[(i,j)] for (i,j) in A)
    obj_flow = quicksum(routing_costs[(i,j)] * demand * x[hub,i,j] for ss, hub, demand in K for (i,j) in A)
    m.setObjective(obj_fixed + obj_flow, GRB.MINIMIZE)

    def callback(model: Model, where):
        if where == GRB.Callback.MIP:
            curr_time = model.cbGet(GRB.Callback.RUNTIME)
            best = model.cbGet(GRB.Callback.MIP_OBJBST)
            bound = model.cbGet(GRB.Callback.MIP_OBJBND)
            gap = abs(best - bound) / max(1e-10, abs(best))

            if best < GRB.INFINITY and bound < GRB.INFINITY:
                times.append(curr_time)
                objs.append(best)
                bounds.append(bound)
                gaps.append(gap)

    times = []
    gaps = []
    objs = []
    bounds = []
    m.optimize(callback)

    if m.Status == GRB.OPTIMAL:
        chosen_edges = [(i,j) for (i,j) in A if y[(i,j)].X > 0.5]
        edge_flows = {}
        for (i, j) in chosen_edges:
            total_flow = sum(x[hub, i, j].X for hub in hubs)
            edge_flows[str((i, j))] = total_flow

        jsonfile = logfile.replace('log', 'json')
        data = {
            'times':times,
            'gaps':gaps,
            'objs':objs,
            'bounds':bounds,
            'chosen_edges': chosen_edges,
            'edge_flows': edge_flows
        }
        with open(jsonfile, 'w') as f:
            json.dump(data, f, indent=4)

        return chosen_edges, edge_flows, m.ObjVal, m
    else:
        print("No feasible optimal solution, status:", m.Status)
        return None, None, None, None

def triangulation_heurstic(selected_rows):
    from scipy.spatial import Delaunay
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

def smaller_graphs(target_node):
    location_df = pd.read_excel("Data/cycle_flows.xlsx", sheet_name=1)
    flows_df = pd.read_excel("Data/cycle_flows.xlsx", sheet_name=2)

    # Combine trips that are symmetric, and add their traveler counts together
    flows_df['sorted_pair'] = flows_df.apply(lambda row: tuple(sorted([row['origin'], row['dest']])), axis=1)
    aggregated_flows = flows_df.groupby('sorted_pair')['count'].sum().reset_index()
    aggregated_flows[['origin', 'dest']] = pd.DataFrame(aggregated_flows['sorted_pair'].tolist(), index=aggregated_flows.index)
    aggregated_flows = aggregated_flows[['origin', 'dest', 'count']]

    flows = aggregated_flows[(aggregated_flows['origin'] == target_node) | (aggregated_flows['dest'] == target_node)]
    # Extract unique nodes
    unique_nodes = pd.unique(flows[['origin', 'dest']].values.ravel('K'))

    # Load and filter node locations
    selected_rows = location_df[location_df['name'].isin(unique_nodes)]
    selected_rows['Latlog'] = "[" + selected_rows["lat"].astype(str) + "," + selected_rows["lon"].astype(str) + "]"

    node_attributes = {
        str(row['name']): {'pos': (row['lat'], row['lon'])}
        for _, row in selected_rows.iterrows()
    }
    total_demand = 0
    for _, row in selected_rows.iterrows():
        node_attributes[str(row['name'])] = {'pos': (row['lat'], row['lon'])}
        if row['name'] != target_node:
            try:
                demand = flows[flows['origin'] == row['name']]['count'].item()
            except ValueError:
                demand = flows[flows['dest'] == row['name']]['count'].item()
            node_attributes[str(row['name'])]['demand'] = demand
            total_demand += demand
    node_attributes['SS0'] = {'pos': (43.65, -79.27), 'demand': total_demand}

    # Step 2: Initialize undirected graph and add nodes
    G = nx.Graph()
    for node, attr in node_attributes.items():
        G.add_node(node, **attr)

    # Step 3: Add edges with distance and initialize flow to 0
    edges = triangulation_heurstic(selected_rows)
    for node1, node2 in edges:
        n1 = str(node1)
        n2 = str(node2)
        lat1, lon1 = node_attributes[n1]['pos']
        lat2, lon2 = node_attributes[n2]['pos']
        distance = local_euclid(lat1, lon1, lat2, lon2)/1000
        fixed_cost = 1_223_000 * distance
        variable_cost = distance
        attr = {'fixed cost': fixed_cost, 'variable cost': variable_cost, 'distance': distance}
        G.add_edge(n1, n2, **attr)

    G = G.to_directed()
    # add directed edges from SS to nodes
    for node in G.nodes:
        if node.startswith('SS'):
            continue
        if node == '1072':
            continue
        n = int(node)
        try:
            optim_x = flows[flows['origin'] == n]['count'].item() / total_demand
        except ValueError:
            optim_x = flows[flows['dest'] == n]['count'].item() / total_demand
        G.add_edge('SS0', node, optim_x=optim_x)
    return G

def show_graph(g):
    import networkx as nx
    import matplotlib.pyplot as plt
    # build position dict from node attributes (OSMnx graphs already have x/y)
    nodes = [n for n in g.nodes if not n.startswith('SS')]
    g = g.subgraph(nodes)
    pos = {n: (d["pos"][0], d["pos"][1]) for n, d in g.nodes(data=True)}

    # assign colors
    zone_to_color = {z: 'blue' for z in g.nodes}
    zone_to_color['1072'] = 'red'
    node_colors = [zone_to_color[str(n)] for n in g.nodes]
    plt.figure(figsize=(30, 30))
    nx.draw(
        g,
        pos,
        node_color=node_colors,
        node_size=250,
        edge_color="black",
        linewidths=1,
        width=6
    )
    plt.title("Road Network by TTS2022 Zone")
    plt.show()

AVG_BIKE_SPEED = 19.47306  # km/h
COST_PER_KM = 1_223_000   # $/km

def compute_total_flow(subgraph):
    return sum(data['flow'] for _, _, data in subgraph.edges(data=True))

def compute_avg_time(subgraph, target_node):
    if target_node not in subgraph:
        print('target node not in graph')
        return float('inf')

    # Dijkstra's to find shortest paths for each commuter
    shortest_paths = nx.single_source_dijkstra_path_length(subgraph, target_node, weight='distance')
    total_time = 0
    total_flow = 0
    for node, time_to_university in shortest_paths.items():
        for neighbor, edge_data in subgraph[node].items():
            flow = edge_data.get('flow', 0)
            total_time += (time_to_university / AVG_BIKE_SPEED) * flow
            total_flow += flow

    if total_flow == 0:
        print('total flow is 0')
        return float('inf')

    avg_commute_time = total_time / total_flow
    return avg_commute_time

def compute_total_cost(subgraph):
    total_cost = sum(data['distance'] * COST_PER_KM for _, _, data in subgraph.edges(data=True))
    return total_cost

def main():
    small_graph = smaller_graphs(1072)
    # show_graph(small_graph)
    hubs = ['1072']
    logfile = 'small_1072.log'
    s= 0
    for u, v, d in small_graph.edges(data=True):
        if u.startswith('SS'):
            s += d['optim_x']
    print(s)
    chosen_edges, edge_flows, val, m = solve_mufnd_gurobi(small_graph, hubs, logfile)
    print()
    g = small_graph.edge_subgraph(chosen_edges)
    g = nx.Graph(g)
    # for u, v in g.edges:
    #     g.edges[u, v]['flow'] = edge_flows[str((u, v))] * g.nodes[u]['demand']

    location_df = pd.read_excel("Data/cycle_flows.xlsx", sheet_name=1)
    flows_df = pd.read_excel("Data/cycle_flows.xlsx", sheet_name=2)

    # Combine trips that are symmetric, and add their traveler counts together
    flows_df['sorted_pair'] = flows_df.apply(lambda row: tuple(sorted([row['origin'], row['dest']])), axis=1)
    aggregated_flows = flows_df.groupby('sorted_pair')['count'].sum().reset_index()
    aggregated_flows[['origin', 'dest']] = pd.DataFrame(aggregated_flows['sorted_pair'].tolist(),
                                                        index=aggregated_flows.index)
    aggregated_flows = aggregated_flows[['origin', 'dest', 'count']]

    flows = aggregated_flows[(aggregated_flows['origin'] == 1072) | (aggregated_flows['dest'] == 1072)]

    flows_by_target = defaultdict(list)
    for _, row in flows.iterrows():
        flows_by_target[str(row['dest'])].append((str(row['origin']), row['count']))
    for u, v in g.edges():
        g.edges[u, v]['flow'] = 0
    for target, flows in flows_by_target.items():
        # Track cumulative flow on each edge for this target
        edge_flow_accumulator = defaultdict(int)
        print(flows)
        for origin, flow_value in flows:
            if origin == target or origin not in g or target not in g:
                continue
            try:
                path = nx.shortest_path(g, source=origin, target=target, weight='distance')
                # Traverse path and accumulate flow
                for i in range(len(path) - 1):
                    u, v = path[i], path[i + 1]
                    edge = tuple(sorted((u, v)))
                    edge_flow_accumulator[edge] += flow_value
            except nx.NetworkXNoPath:
                print('no path')
                continue

        for (u, v), flow in edge_flow_accumulator.items():
            g.edges[u, v]['flow'] += flow

    g.remove_node('SS0')
    print(g)
    # show_graph(g)
    for n, d in g.nodes(data=True):
        print(d)
        break
    for _, _, d in g.edges(data=True):
        print(d)
        break
    print('Total flow:', compute_total_flow(g))
    print('Avg time: ', compute_avg_time(g, '1072'))
    print('Total cost: ', compute_total_cost(g))


if __name__ == "__main__":
    main()