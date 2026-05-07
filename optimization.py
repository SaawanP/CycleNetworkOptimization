from data import get_optimization_graphs, create_test_val_train_sets, show_graph
from gurobipy import Model, GRB, quicksum
import numpy as np
import os
import json
from data import local_euclid

def solve_mufnd_gurobi(graph, hubs, logfile=None):
    N = list(graph.nodes())
    A = list(graph.edges())
    m = Model("MUFND")
    m.Params.MIPGap = 0.01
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

        return chosen_edges, m.ObjVal, m
    else:
        print("No feasible optimal solution, status:", m.Status)
        return None, None, None

def main():
    from tts_parser import parse_tts_flows
    demand_mtx, traffic_zone_index = parse_tts_flows('raw_data/tts_TZ_OD.txt')
    all_zones = sorted(list(traffic_zone_index.keys()))
    zones_train, zones_val, zones_test = create_test_val_train_sets(all_zones)
    print(zones_train)
    print(len(zones_train), len(zones_val), len(zones_test))
    decrease_in_edges = []
    time_to_solve = []
    for graph, hub_nodes, hub_zones in get_optimization_graphs(zones_train, demand_mtx, traffic_zone_index):
        # TODO redo 1111
        print()
        print('hubs', hub_zones)
        file = f"gurobi_smaller/{hub_zones}.log"
        if os.path.exists(file):
            continue
        edges, val, model = solve_mufnd_gurobi(graph, hub_nodes, logfile=file)
        time_to_solve.append(model.Runtime)
        print('number of edge before', len(graph.edges()))
        g = graph.edge_subgraph(edges)
        print('number of edge after', len(g.edges()))
        decrease_in_edges.append(len(graph.edges()) - len(g.edges()))
    # print('mean edge decrease:', np.mean(decrease_in_edges))
    # print('mean time to solve:', np.mean(time_to_solve))

if __name__ == '__main__':
    main()
