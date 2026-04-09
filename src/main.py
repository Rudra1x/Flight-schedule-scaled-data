# --- Update src/main.py ---
import os
import networkx as nx
import pickle
import config
from logger import log  # Import our new logger
from data_processor import load_and_clean_data, engineer_features
from graph_builder import generate_feasible_edges, build_directed_graph
from decomposition import create_time_windows, partition_with_louvain

def main():
    log.info("--- Starting Tail Assignment Pipeline ---")
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    
    # Phase 1: Data Engineering
    log.info("Phase 1: Data Engineering started.")
    raw_df = load_and_clean_data(config.DATA_FILE)
    processed_df = engineer_features(raw_df)
    
    log.info(f"Total Scheduled Flights: {len(processed_df)}")
    log.info(f"Total Unique Aircraft Needed (Theoretical Max): {processed_df['Aircraft Registration'].nunique()}")
    
    edges_df = generate_feasible_edges(processed_df)
    log.info(f"Phase 1 Complete. Generated {len(edges_df)} feasible edges.")
    
    # Phase 2: Graph Construction
    log.info("Phase 2: Graph Construction started.")
    flight_graph = build_directed_graph(processed_df, edges_df)
    
    graph_path = os.path.join(config.OUTPUT_DIR, "flight_network.gpickle")
    with open(graph_path, 'wb') as f:
        pickle.dump(flight_graph, f)
    log.info(f"Phase 2 Complete. Graph saved to {graph_path}")
    
    # Phase 3: Decomposition & Partitioning
    log.info("Phase 3: Decomposition Phase started.")
    time_windows = create_time_windows(flight_graph)
    
    all_qubo_clusters = []
    
    for tw in time_windows:
        clusters = partition_with_louvain(tw)
        all_qubo_clusters.extend(clusters)
        
        cluster_sizes = [c['graph'].number_of_nodes() for c in clusters]
        log.info(f"Window {tw['window_id']} ({tw['start'].strftime('%H:%M')} to {tw['end'].strftime('%H:%M')}): "
                 f"Split into {len(clusters)} clusters. Sizes: {cluster_sizes}")
              
    clusters_path = os.path.join(config.OUTPUT_DIR, "qubo_clusters.gpickle")
    with open(clusters_path, 'wb') as f:
        pickle.dump(all_qubo_clusters, f)
        
    log.info(f"Phase 3 Complete. Saved {len(all_qubo_clusters)} total QUBO-ready clusters.")
    log.info("--- Pipeline Execution Finished Successfully ---")

if __name__ == "__main__":
    main()