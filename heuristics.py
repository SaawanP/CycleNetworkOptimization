import networkx as nx

def mst(graph):
    return nx.minimum_spanning_tree(graph)

def hub_and_spoke(graph, target_node, corridor_threshold=0.20, ret_num_comp=False):
    edge_usage = {}

    for node in graph.nodes:
        if node == target_node:
            continue
        try:
            path = nx.shortest_path(graph, node, target_node)
        except nx.NetworkXNoPath:
            continue

        for u, v in zip(path[:-1], path[1:]):
            e = tuple(sorted((u, v)))
            edge_usage[e] = edge_usage.get(e, 0) + 1

    max_usage = max(edge_usage.values())
    selected_edges = [
        e for e, count in edge_usage.items()
        if count >= corridor_threshold * max_usage
    ]

    H = graph.edge_subgraph(selected_edges).copy()
    print('num components', nx.number_connected_components(H))
    return H


def tree_knitting(graph, target_node):
    def cumulative_distances(path, graph):
        dist = [0.0]
        for u, v in zip(path[:-1], path[1:]):
            w = graph[u][v].get("weight", 1)
            dist.append(dist[-1] + w)
        return dist

    def split_path_topologically(path, graph, threshold=1.05):
        if len(path) <= 2:
            return [path]

        dists = cumulative_distances(path, graph)
        total = dists[-1]

        # pick best “middle” node by cumulative distance
        half = total / 2
        mid_index = min(range(len(path)), key=lambda i: abs(dists[i] - half))

        # early stop condition
        direct = graph[path[0]][path[-1]].get("weight", total + 1e9) \
            if graph.has_edge(path[0], path[-1]) else None
        if direct is not None and total <= threshold * direct:
            return [path]

        left = split_path_topologically(path[:mid_index + 1], graph, threshold)
        right = split_path_topologically(path[mid_index:], graph, threshold)

        return left + right

    all_edges = set()

    for node in graph.nodes:
        if node == target_node:
            continue

        try:
            path = nx.shortest_path(graph, node, target_node, weight="weight")
        except nx.NetworkXNoPath:
            continue

        split_paths = split_path_topologically(path, graph)

        for chunk in split_paths:
            for u, v in zip(chunk[:-1], chunk[1:]):
                all_edges.add((u, v))

    H = graph.edge_subgraph(all_edges).copy()
    return H

