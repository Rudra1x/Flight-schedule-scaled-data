# src/decomposition.py
import networkx as nx
from datetime import timedelta
from logger import log
try:
    import community as community_louvain
except ImportError:
    raise ImportError("Please install the Louvain library: pip install python-louvain")

import config

def create_time_windows(G: nx.DiGraph) -> list:
    """
    Slices the global graph into overlapping chronological time windows.
    """
    log.info(f"Slicing graph into {config.WINDOW_SIZE_HOURS}-hour windows with {config.OVERLAP_HOURS}-hour overlaps...")
    
    # 1. Find absolute start and end times across all flights
    all_times = []
    for _, data in G.nodes(data=True):
        all_times.extend([data['departure'], data['arrival']])
        
    start_time = min(all_times)
    end_time = max(all_times)
    
    windows = []
    current_start = start_time
    step_size = timedelta(hours=(config.WINDOW_SIZE_HOURS - config.OVERLAP_HOURS))
    window_duration = timedelta(hours=config.WINDOW_SIZE_HOURS)
    
    window_id = 1
    while current_start < end_time:
        current_end = current_start + window_duration
        
        # 2. Gather nodes active in this window
        window_nodes = []
        for node, data in G.nodes(data=True):
            # Include if departure OR arrival falls within the window boundaries
            if (current_start <= data['departure'] < current_end) or \
               (current_start <= data['arrival'] < current_end):
                window_nodes.append(node)
                
        sub_g = G.subgraph(window_nodes).copy()
        
        if sub_g.number_of_nodes() > 0:
            windows.append({
                'window_id': window_id,
                'start': current_start,
                'end': current_end,
                'graph': sub_g
            })
            window_id += 1
            
        current_start += step_size
        
    log.info(f"Created {len(windows)} overlapping time windows.")
    return windows

def partition_with_louvain(window_dict: dict) -> list:
    """
    Applies Louvain community detection to a time window graph to create QUBO-sized clusters.
    """
    window_graph = window_dict['graph']
    
    # Louvain requires an undirected graph to calculate modularity
    undirected_G = window_graph.to_undirected()
    
    # Compute the best partition based on our edge weights (turnaround costs)
    # Note: Louvain minimizes, so it groups nodes that are tightly connected
    partition = community_louvain.best_partition(undirected_G, weight='weight')
    
    # Group nodes by their community ID
    clusters = {}
    for node, comm_id in partition.items():
        if comm_id not in clusters:
            clusters[comm_id] = []
        clusters[comm_id].append(node)
        
    # Extract the directed subgraphs for each community
    cluster_graphs = []
    for comm_id, nodes in clusters.items():
        cluster_graphs.append({
            'window_id': window_dict['window_id'],
            'cluster_id': comm_id,
            'graph': window_graph.subgraph(nodes).copy()
        })
        
    return cluster_graphs