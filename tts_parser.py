def parse_tts_flows(filename):
    start = False
    traffic_zones_index = {}
    demand = {}

    index = 0
    with open(filename, 'r') as f:
        for line in f.readlines():
            line = line.strip().split()
            if not start:
                if line == ['tts22_orig', 'tts22_dest', 'total']:
                    start = True
                continue
            origin_tz, dest_tz, count = map(int, line)
            if origin_tz not in traffic_zones_index:
                traffic_zones_index[origin_tz] = index
                index += 1
            if dest_tz not in traffic_zones_index:
                traffic_zones_index[dest_tz] = index
                index += 1
            demand.setdefault(origin_tz, {})
            demand[origin_tz][dest_tz] = count

    import numpy as np
    mtx = np.zeros(shape=(len(traffic_zones_index), len(traffic_zones_index)))
    for i, (origin, dests) in enumerate(demand.items()):
        for dest, count in dests.items():
            origin_index = traffic_zones_index[origin]
            dest_index = traffic_zones_index[dest]
            mtx[origin_index][dest_index] = count
    return mtx, traffic_zones_index

if __name__ == "__main__":
    mtx, traffic_zones_index = parse_tts_flows('raw_data/tts_TZ_OD.txt')
