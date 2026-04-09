# src/main.py
import os
import networkx as nx
import pickle
import config
from logger import log
from data_processor import load_and_clean_data, engineer_features
from graph_builder import generate_feasible_edges, build_directed_graph
from decomposition import create_time_windows, partition_with_louvain
from qubo_builder import build_cluster_bqm, solve_bqm
from route_stitcher import build_and_repair_routes

def main():
    log.info("--- Starting Tail Assignment Pipeline ---")
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    
    # ---------------------------------------------------------
    # Phase 1: Data Engineering
    # ---------------------------------------------------------
    log.info("Phase 1: Data Engineering started.")
    raw_df = load_and_clean_data(config.DATA_FILE)
    processed_df = engineer_features(raw_df)
    
    log.info(f"Total Scheduled Flights: {len(processed_df)}")
    log.info(f"Total Unique Aircraft Needed (Theoretical Max): {processed_df['Aircraft Registration'].nunique()}")
    
    edges_df = generate_feasible_edges(processed_df)
    log.info(f"Phase 1 Complete. Generated {len(edges_df)} feasible edges.")
    
    # ---------------------------------------------------------
    # Phase 2: Graph Construction
    # ---------------------------------------------------------
    log.info("\nPhase 2: Graph Construction started.")
    flight_graph = build_directed_graph(processed_df, edges_df)
    
    graph_path = os.path.join(config.OUTPUT_DIR, "flight_network.gpickle")
    with open(graph_path, 'wb') as f:
        pickle.dump(flight_graph, f)
    log.info(f"Phase 2 Complete. Graph saved to {graph_path}")
    
    # ---------------------------------------------------------
    # Phase 3: Decomposition & Partitioning
    # ---------------------------------------------------------
    log.info("\nPhase 3: Decomposition Phase started.")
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

    # ---------------------------------------------------------
    # Phase 4: Sub-QUBO Optimization (Quantum-Inspired Annealing)
    # ---------------------------------------------------------
    log.info("\n--- Phase 4: Sub-QUBO Optimization started ---")
    
    # Good MLOps practice: Reloading from disk simulates a resumable pipeline
    if not os.path.exists(clusters_path):
        log.error(f"Could not find {clusters_path}. Please ensure Phase 3 completed.")
        return
        
    with open(clusters_path, 'rb') as f:
        all_qubo_clusters_loaded = pickle.load(f)
        
    log.info(f"Loaded {len(all_qubo_clusters_loaded)} clusters from disk.")
    
    optimized_sub_routes = []
    
    for cluster in all_qubo_clusters_loaded:
        cluster_id = cluster['cluster_id']
        window_id = cluster['window_id']
        sub_graph = cluster['graph']
        
        # Skip trivial clusters (e.g., just 1 isolated flight)
        if sub_graph.number_of_nodes() < 2:
            log.info(f"Window {window_id} | Cluster {cluster_id}: Skipped (Too small)")
            continue
            
        # 1. Build the QUBO
        bqm, penalty = build_cluster_bqm(sub_graph)
        
        # 2. Solve the QUBO using Simulated Annealing + Steepest Descent
        selected_edges, energy = solve_bqm(bqm, num_reads=100)
        
        optimized_sub_routes.extend(selected_edges)
        
        log.info(f"Window {window_id} | Cluster {cluster_id}: "
                 f"Solved {len(bqm.variables)} vars. "
                 f"Selected {len(selected_edges)} optimal connections. "
                 f"(Energy: {energy:.2f})")
                 
    # Save the optimized route fragments
    routes_path = os.path.join(config.OUTPUT_DIR, "optimized_sub_routes.pkl")
    with open(routes_path, 'wb') as f:
        pickle.dump(optimized_sub_routes, f)
        
    log.info(f"Phase 4 Complete. Total optimal connections found: {len(optimized_sub_routes)}")
    log.info(f"Sub-routes saved to {routes_path}")    

    # ---------------------------------------------------------
    # Phase 5: Tail Path Construction & Global Repair
    # ---------------------------------------------------------
    log.info("\n--- Phase 5: Route Stitching & Global Repair started ---")
    
    # Stitch the fragments and repair window overlap conflicts
    final_routes = build_and_repair_routes(optimized_sub_routes, flight_graph)
    
    # Save the final unbroken routes
    final_routes_path = os.path.join(config.OUTPUT_DIR, "final_candidate_routes.pkl")
    with open(final_routes_path, 'wb') as f:
        pickle.dump(final_routes, f)
        
    log.info(f"Phase 5 Complete. Generated {len(final_routes)} flyable aircraft schedules.")
    
    # Display a sample of the results
    log.info("\n--- Sample Optimized Aircraft Routes ---")
    for i in range(min(5, len(final_routes))):
        log.info(f"Route {i+1}: {' -> '.join(final_routes[i])}")
        
    log.info("\n--- Pipeline Execution Finished Successfully ---")

if __name__ == "__main__":
    main()