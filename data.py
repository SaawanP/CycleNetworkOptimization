import json
import time
import math
import geopandas as gpd
import networkx as nx
import osmnx as ox
import matplotlib.pyplot as plt
import numpy as np
import random
from sklearn.model_selection import train_test_split

bike_filter = (
    '["highway"]' # must have a highway tag
    '["bicycle"!~"no"]' # exclude where bicycle=no
    '["access"!~"private"]' # exclude private access
    '["highway"!~"(motorway|motorway_link|trunk|trunk_link)"]' # exclude freeways and highspeed roads
    '["highway"~"(cycleway|path|residential|living_street|service|unclassified|primary)"]'
)
seed = 0
np.random.seed(seed)
random.seed(seed)

def get_zones(filename):
    zones = gpd.read_file(filename)
    zones = zones.to_crs('EPSG:4326')
    print("CRS:", zones.crs)
    print("Number of records:", len(zones))
    print("Columns:", list(zones.columns))
    return zones

def save_osm_networks():
    zones = get_zones("raw_data/tts2022_v1_1_shapefile.shp")
    for i, row in zones.iterrows():
        geom = row.geometry
        print(row.TTS2022)
        try:
            Gi = ox.graph_from_polygon(geom, custom_filter=bike_filter, truncate_by_edge=True, simplify=False)
        except ValueError as e:
            print(e)
            continue
        nx.write_graphml(Gi, f'traffic_zone_graphs/{row.TTS2022}.graphml')

def save_centroids():
    zones = get_zones("raw_data/tts2022_v1_1_shapefile.shp")
    centroids = {}
    for i, row in zones.iterrows():
        geom = row.geometry
        centroids[row.TTS2022] = (geom.centroid.x, geom.centroid.y)

    with open("centroids.json", "w") as f:
        json.dump(centroids, f, indent=2)

def load_centroids():
    with open("centroids.json", "r") as f:
        centroids = json.load(f)
    return centroids

def combine_traffic_zones(TTS2022s, hub_ids):
    graphs = []
    for tz in TTS2022s:
        try:
            Gi = nx.read_graphml(f'traffic_zone_graphs/{tz}.graphml')
        except FileNotFoundError:
            if tz in hub_ids:
                print(f'Hub zone {tz} file not found')
                return None
            continue
        nx.set_node_attributes(Gi, tz, 'traffic_zone')
        if Gi.is_multigraph():
            Gi = nx.DiGraph(Gi)
        for u, v, data in Gi.edges(data=True):
            data['weight'] = data['length']
            if data['oneway']:
                cop = data.copy()
                cop['reversed'] = not cop['reversed']
                Gi.add_edge(v, u, **cop)
        graphs.append(Gi)

    # Combine graphs
    if len(graphs) == 0:
        return None
    G = nx.compose_all(graphs)
    return G

def show_graph(g):
    # build position dict from node attributes (OSMnx graphs already have x/y)
    nodes = [n for n in g.nodes if not n.startswith('SS')]
    g = g.subgraph(nodes)
    pos = {n: (d["x"], d["y"]) for n, d in g.nodes(data=True)}

    # get zone attribute
    node_zones = nx.get_node_attributes(g, "traffic_zone")
    unique_zones = sorted(set(node_zones.values()))

    # assign colors
    cmap = plt.get_cmap("tab20", len(unique_zones))
    zone_to_color = {z: cmap(i) for i, z in enumerate(unique_zones)}
    node_colors = [zone_to_color.get(node_zones.get(n)) for n in g.nodes]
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

def label_nodes(G, demand_dict, traffic_zone_index):
    attrs = {node: {'hub': False} for node in G.nodes()}

    # Pick the central node of hub zone as the hub node
    zones = set(str(d.get('traffic_zone')) for n, d in G.nodes(data=True))
    centroids = load_centroids()
    centroids = {k: v for k, v in centroids.items() if int(k) in demand_dict.keys()}
    hub_nodes = {k: (float('inf'), 0) for k in centroids.keys()}
    zone_size = {zone: 0 for zone in zones}
    for node, data in G.nodes(data=True):
        zone = str(data['traffic_zone'])
        zone_size[zone] += 1
        if zone not in hub_nodes.keys():
            continue
        dist, _ = hub_nodes[zone]
        cur_dist = local_euclid(*centroids[zone], data['x'], data['y'])
        if cur_dist < dist:
            hub_nodes[zone] = (cur_dist, node)
    for _, node in hub_nodes.values():
        attrs[node]['hub'] = True
    for zone, _ in demand_dict.items():
        zone_size[str(zone)] -= 1

    # Label demand to each hub for non-hub nodes
    for node, data in attrs.items():
        if data['hub']:
            continue
        zone = G.nodes[node]['traffic_zone']
        data['demand'] = {}
        for hub_zone, flows in demand_dict.items():
            data['demand'][hub_zone] = flows[traffic_zone_index[zone]] / zone_size[str(zone)]

    nx.set_node_attributes(G, attrs)

    def edge_attr(d):
        # Construction cost of the edge is the fixed cost
        # The variable cost per person is the difficulty for people to use that edge
        # which is currently the length of the edge but can be changed to be more complex later on
        construction_cost = 1_223_000
        attr = {'fixed cost': d['length']*construction_cost, 'variable cost': d['length']}
        return attr
    edge_attrs = {(u, v): edge_attr(data) for u, v, data in G.edges(data=True)}
    nx.set_edge_attributes(G, edge_attrs)
    return hub_nodes

def local_euclid(lat1, lon1, lat2, lon2):
    R = 6371008.8
    m_per_deg = 2 * math.pi * R / 360.0
    latm = math.radians((lat1 + lat2) / 2.0)  # use mean latitude
    dx = (lon2 - lon1) * math.cos(latm) * m_per_deg
    dy = (lat2 - lat1) * m_per_deg
    return math.hypot(dx, dy)  # meters

def get_graph(zone_ids, demand_mtx, traffic_zone_index):
    # Get overall graph which may contain multiple components
    all_valid_zones = []
    flows_dict = {}
    for zone_id in zone_ids:
        flows = demand_mtx[traffic_zone_index[zone_id]]
        flows_dict[zone_id] = flows
        valid_zones = np.array(list(traffic_zone_index.keys()))[flows != 0]
        if zone_id not in valid_zones:
            valid_zones = np.append(valid_zones, zone_id)
        all_valid_zones.append(valid_zones)
    all_valid_zones = list(set(np.array(all_valid_zones).flatten()))
    G: nx.DiGraph = combine_traffic_zones(all_valid_zones, zone_ids)
    if G is None:
        return None

    def check_potential_graph(graph):
        seen_zones = set()
        for n, d in graph.nodes(data=True):
            z = str(d['traffic_zone'])
            seen_zones.add(z)

        # Ensure all hub zones exist in the graph
        for z in zone_ids:
            if str(z) not in seen_zones:
                return False
        for n, flows in flows_dict.items():
            all_d = []
            for z in seen_zones:
                z = int(z)
                d = flows[traffic_zone_index[z]]
                all_d.append(d)
            all_d = np.array(all_d)
            # If all demand to a hub is 0 then the problem reduced to another case
            if np.all(all_d == 0):
                return False
        return True

    # Look for largest set of vertices that are valid
    node_sets = sorted(nx.weakly_connected_components(G), key=len, reverse=True)
    G_potential = None
    for node_set in node_sets:
        G_potential = G.subgraph(node_set)
        if not check_potential_graph(G_potential):
            G_potential = None
            continue
        break
    if G_potential is None:
        return None

    G = nx.DiGraph(G_potential)
    hubs = label_nodes(G, flows_dict, traffic_zone_index)
    hub_nodes = []
    for _, node in hubs.values():
        hub_nodes.append(node)
    return G, hub_nodes

def get_single_hub_graphs(zones, demand_mtx, traffic_zone_index):
    for zone in zones:
        zone_ids = [zone]
        out = get_graph(zone_ids, demand_mtx, traffic_zone_index)
        if out is None:
            continue
        G, hub_nodes = out
        yield G, hub_nodes, zone_ids

def create_test_val_train_sets(all_zones):
    zones_train, zones_temp = train_test_split(all_zones, test_size=0.30, random_state=seed)
    zones_val, zones_test = train_test_split(zones_temp, test_size=0.50, random_state=seed)
    return zones_train, zones_val, zones_test

def get_gnn_graphs(zones, demand_mtx, traffic_zone_index):
    for graph, hub_nodes, hub_zones in get_single_hub_graphs(zones, demand_mtx, traffic_zone_index):
        yield nx.Graph(graph)

def get_optimization_graphs(zones, demand_mtx, traffic_zone_index):
    for graph, hub_nodes, hub_zones in get_single_hub_graphs(zones, demand_mtx, traffic_zone_index):
        all_nodes = list(graph.nodes())
        zones_in_G = set(str(d.get('traffic_zone')) for n, d in graph.nodes(data=True))
        demand_dict = {hub: sum(demand_mtx[traffic_zone_index[int(hub)]][traffic_zone_index[int(zone)]]
                                for zone in zones_in_G)
                       for hub in hub_zones}
        for node in hub_nodes:
            all_nodes.remove(node)
        super_nodes = [(f'SS{i}', {'demand': demand_dict[zone]}) for i, zone in enumerate(hub_zones)]
        new_edges = [(ss, node, {'optim_x': graph.nodes[node]['demand'][zone]/ demand_dict[zone], 'optim_y': 1})
            for (ss, d), zone in zip(super_nodes, hub_zones)
            for node in all_nodes
        ]
        graph.add_nodes_from(super_nodes)
        graph.add_edges_from(new_edges)
        yield graph, hub_nodes, hub_zones

def convert_data_to_xlsx():
    import openpyxl
    wb = openpyxl.Workbook()
    sheet = wb.active
    sheet.title = 'properties'

    location_sheet = wb.create_sheet('locations')
    centroids = load_centroids()
    location_sheet.append(['id', 'name', 'lat', 'lon'])
    for zone, location in centroids.items():
        location_sheet.append([zone, zone, location[1], location[0]])

    flow_sheet = wb.create_sheet('flows')
    from tts_parser import parse_tts_flows
    demand_mtx, traffic_zone_index = parse_tts_flows('raw_data/tts_TZ_OD.txt')
    flow_sheet.append(['origin', 'dest', 'count'])
    for target_zone, demands in zip(traffic_zone_index.keys(), demand_mtx):
        for starting_zone, index in traffic_zone_index.items():
            if demands[index] == 0:
                continue
            flow_sheet.append([target_zone, starting_zone, demands[index]])

    wb.save('raw_data/cycle_flows.xlsx')

def main():
    from tts_parser import parse_tts_flows
    demand_mtx, traffic_zone_index = parse_tts_flows('raw_data/tts_TZ_OD.txt')
    all_zones = sorted(list(traffic_zone_index.keys()))
    zones_train, zones_val, zones_test = create_test_val_train_sets(all_zones)
    print(len(zones_train), len(zones_val), len(zones_test))
    start = time.process_time()
    for graph, _, hub_zones in get_single_hub_graphs(zones_train, demand_mtx, traffic_zone_index):
        print(hub_zones)
        print(len(graph))
        # show_graph(graph)
    print('Total graph generating time (min):', (time.process_time() - start)/60)

if __name__ == "__main__":
    main()
