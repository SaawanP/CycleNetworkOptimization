import os
import json
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import networkx as nx
import numpy as np
from sympy.codegen.ast import continue_

from data import get_single_hub_graphs, show_graph, create_test_val_train_sets
from heuristics_optimization.optim_functions import compute_total_cost, AVG_BIKE_SPEED
from heuristics import mst, hub_and_spoke, tree_knitting
from tts_parser import parse_tts_flows

demand_mtx, traffic_zone_index = parse_tts_flows('raw_data/tts_TZ_OD.txt')
directory = 'gurobi_smaller'

def create_graphs():
    completion_times = []
    graph_size = []
    redo = []
    for item in os.listdir(directory):
        full_path = os.path.join(directory, item)
        if not os.path.isfile(full_path):
            continue
        if not full_path.endswith('.json'):
            continue

        with open(full_path, 'r') as f:
            print(full_path)
            data = json.load(f)
            times = data['times']
            if len(times) == 0:
                continue
            bounds = data['bounds']
            objs = data['objs']
            gaps = data['gaps']
            completion_times.append(times[-1])
        tz = int(item.split('.')[0].replace('[', '').replace(']', ''))
        G = next(get_single_hub_graphs([tz], demand_mtx, traffic_zone_index))[0]
        graph_size.append(len(G.nodes()))
    completion_times, graph_size = zip(*sorted(zip(completion_times, graph_size)))
    percent_complete = [i/len(completion_times) for i in range(len(completion_times))]
    print('mean completion time', np.mean(completion_times))
    print('total time', sum(completion_times))

    fig, ax = plt.subplots()
    ax.plot(completion_times, percent_complete, linewidth=2)
    plt.xlabel("Completion Time (s)")
    plt.ylabel("Percentage of instances complete")
    plt.title("Solve time to 1% optimality")
    plt.grid(True)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(base=3600))
    plt.show()

    fig, ax = plt.subplots()
    ax.scatter(graph_size, completion_times)
    plt.xlabel("Number of nodes in graph")
    plt.ylabel("Completion Time (s)")
    plt.title("Graph size")
    plt.grid(True)
    ax.yaxis.set_major_locator(ticker.MultipleLocator(base=3600))
    plt.show()

def use_heuristics(zone):
    try:
        G, target_nodes, _ = next(get_single_hub_graphs([zone], demand_mtx, traffic_zone_index))
    except StopIteration:
        return None
    target_node = target_nodes[0]
    G = nx.Graph(G)
    mst_graph = mst(G)
    hs_graph = hub_and_spoke(G, target_node, corridor_threshold=0)
    tree = tree_knitting(G, target_node)
    # show_graph(G)
    # show_graph(mst_graph)
    # show_graph(hs_graph)
    # show_graph(tree)
    return G, mst_graph, hs_graph, tree, target_node

def use_metrics(graph, target_node, zone):
    def compute_avg_time(subgraph, target_node=7042, weight_attr='distance', zone=None):
        if target_node not in subgraph:
            print(f'Target node {target_node} is not in the subgraph')
            return float('inf')

        # Dijkstra's to find the shortest paths for each commuter
        shortest_paths = nx.single_source_dijkstra_path_length(subgraph, target_node, weight=weight_attr)

        total_time = 0
        total_flow = 0
        for node, distance_to_target in shortest_paths.items():
            # time, flow = flow_func(subgraph, node, distance_to_target)
            if subgraph.nodes[node]['hub']:
                continue
            total_time += (distance_to_target / AVG_BIKE_SPEED) * subgraph.nodes[node]['demand'][zone]
            # total_flow += flow

        # if total_flow == 0:
        #     return float('inf')

        avg_commute_time = total_time
        return avg_commute_time
    def compute_total_flow(subgraph):
        return sum(data['demand'][zone] for _, data in subgraph.nodes(data=True) if not data['hub'])

    total_flow = compute_total_flow(graph)
    avg_time = compute_avg_time(graph, target_node=target_node, weight_attr='weight', zone=zone)
    total_cost = compute_total_cost(graph, distance_attr='length')
    return total_flow, avg_time, total_cost

def main():
    all_zones = sorted(list(traffic_zone_index.keys()))
    zones_train, zones_val, zones_test = create_test_val_train_sets(all_zones)
    mst_percent_change = {'flow': [], 'time': [], 'cost': []}
    hs_percent_change = {'flow': [], 'time': [], 'cost': []}
    tree_percent_change = {'flow': [], 'time': [], 'cost': []}
    optimization_percent_change = {'flow': [], 'time': [], 'cost': []}
    for i, zone in enumerate(zones_train):
        print(f'{i+1}/{len(zones_train)}', zone)
        if zone in [1051, 1304]:
            continue
        # ret = use_heuristics(zone)
        # if ret is None:
        #     continue
        # G, mst_graph, hs_graph, tree, target_node = ret
        try:
            G, target_nodes, _ = next(get_single_hub_graphs([zone], demand_mtx, traffic_zone_index))
            G = nx.Graph(G)
            target_node = target_nodes[0]
        except StopIteration:
            continue
        baseline_flow, baseline_time, baseline_cost = use_metrics(G, target_node, zone)

        # mst_flow, mst_time, mst_cost = use_metrics(mst_graph, target_node, zone)
        # mst_percent_change['flow'].append(mst_flow / baseline_flow)
        # mst_percent_change['time'].append(mst_time / baseline_time)
        # mst_percent_change['cost'].append(mst_cost / baseline_cost)
        #
        # hs_flow, hs_time, hs_cost = use_metrics(hs_graph, target_node, zone)
        # hs_percent_change['flow'].append(hs_flow / baseline_flow)
        # hs_percent_change['time'].append(hs_time / baseline_time)
        # hs_percent_change['cost'].append(hs_cost / baseline_cost)
        #
        # tree_flow, tree_time, tree_cost = use_metrics(tree, target_node, zone)
        # tree_percent_change['flow'].append(tree_flow / baseline_flow)
        # tree_percent_change['time'].append(tree_time / baseline_time)
        # tree_percent_change['cost'].append(tree_cost / baseline_cost)

        full_path = os.path.join(directory, f'[{zone}].json')
        with open(full_path, 'r') as f:
            data = json.load(f)
            if not 'chosen_edges' in data:
                continue
            edges = list(map(tuple, data['chosen_edges']))
            sub = G.edge_subgraph(edges)
        # show_graph(sub)
        sub_flow, sub_time, sub_cost = use_metrics(sub, target_node, zone)
        print(sub_time)
        optimization_percent_change['flow'].append(sub_flow / baseline_flow)
        optimization_percent_change['time'].append(sub_time / baseline_time)
        optimization_percent_change['cost'].append(sub_cost / baseline_cost)

    # print('MST')
    # mst_avg_flow_change = np.mean(mst_percent_change['flow'])
    # mst_avg_time_change = np.mean(mst_percent_change['time'])
    # mst_avg_cost_change = np.mean(mst_percent_change['cost'])
    # print(f'\tAvg flow: {mst_avg_flow_change}')
    # print(f'\tAvg time: {mst_avg_time_change}')
    # print(f'\tAvg cost: {mst_avg_cost_change}')
    #
    # print('Hub and spoke')
    # hs_avg_flow_change = np.mean(hs_percent_change['flow'])
    # hs_avg_time_change = np.mean(hs_percent_change['time'])
    # hs_avg_cost_change = np.mean(hs_percent_change['cost'])
    # print(f'\tAvg flow: {hs_avg_flow_change}')
    # print(f'\tAvg time: {hs_avg_time_change}')
    # print(f'\tAvg cost: {hs_avg_cost_change}')
    #
    # print('Tree')
    # tree_avg_flow_change = np.mean(tree_percent_change['flow'])
    # tree_avg_time_change = np.mean(tree_percent_change['time'])
    # tree_avg_cost_change = np.mean(tree_percent_change['cost'])
    # print(f'\tAvg flow: {tree_avg_flow_change}')
    # print(f'\tAvg time: {tree_avg_time_change}')
    # print(f'\tAvg cost: {tree_avg_cost_change}')

    print('Optimization')
    optim_avg_flow_change = np.mean(optimization_percent_change['flow'])
    optim_avg_time_change = np.mean(optimization_percent_change['time'])
    optim_avg_cost_change = np.mean(optimization_percent_change['cost'])
    print(f'\tAvg flow: {optim_avg_flow_change}')
    print(f'\tAvg time: {optim_avg_time_change}')
    print(f'\tAvg cost: {optim_avg_cost_change}')

if __name__ == '__main__':
    create_graphs()