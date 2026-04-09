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
from tail_assigner import assign_physical_tails
from iterative_optimizer import run_iterative_improvement
from exporter import export_schedule_to_csv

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
    log.info(f"Total Unique Aircraft Available in Fleet: {processed_df['Aircraft Registration'].nunique()}")
    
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
    
    if not os.path.exists(clusters_path):
        log.error(f"Could not find {clusters_path}. Please ensure Phase 3 completed.")
        return
        
    with open(clusters_path, 'rb') as f:
        all_qubo_clusters_loaded = pickle.load(f)
        
    optimized_sub_routes = []
    
    for cluster in all_qubo_clusters_loaded:
        cluster_id = cluster['cluster_id']
        window_id = cluster['window_id']
        sub_graph = cluster['graph']
        
        if sub_graph.number_of_nodes() < 2:
            continue
            
        # 1. Build the QUBO
        bqm, penalty = build_cluster_bqm(sub_graph)
        
        # 2. Solve using Simulated Annealing + Steepest Descent (Hybrid approach)
        selected_edges, energy = solve_bqm(bqm, num_reads=100)
        optimized_sub_routes.extend(selected_edges)
        
        log.info(f"Window {window_id} | Cluster {cluster_id}: "
                 f"Solved {len(bqm.variables)} vars. Energy: {energy:.2f}")
                 
    routes_path = os.path.join(config.OUTPUT_DIR, "optimized_sub_routes.pkl")
    with open(routes_path, 'wb') as f:
        pickle.dump(optimized_sub_routes, f)
    log.info(f"Phase 4 Complete. Optimal connections saved to {routes_path}")

    # ---------------------------------------------------------
    # Phase 5: Route Stitching & Global Repair
    # ---------------------------------------------------------
    log.info("\n--- Phase 5: Route Stitching & Global Repair started ---")
    final_routes = build_and_repair_routes(optimized_sub_routes, flight_graph)
    log.info(f"Phase 5 Complete. Generated {len(final_routes)} flyable aircraft schedules.")
    
    # ---------------------------------------------------------
    # Phase 11: Final Physical Tail Assignment
    # ---------------------------------------------------------
    log.info("\n--- Phase 11: Final Tail Assignment started ---")
    
    # Capture both the assigned schedule and the orphaned routes
    physical_schedule, unassigned_routes = assign_physical_tails(final_routes, processed_df)
    
    # ---------------------------------------------------------
    # Phase 13: Iterative Improvement (Large Neighborhood Search)
    # ---------------------------------------------------------
    if unassigned_routes:
        log.info(f"\n--- Phase 13: Iterative Improvement started ({len(unassigned_routes)} orphans) ---")
        # Attempt to inject orphans into existing routes without breaking constraints
        physical_schedule = run_iterative_improvement(
            physical_schedule, 
            unassigned_routes, 
            processed_df,
            iterations=3 # Number of global re-optimization loops
        )

    # ---------------------------------------------------------
    # Final Export: Human-Readable operational schedule
    # ---------------------------------------------------------
    log.info("\n--- Final Step: Exporting Operational Schedule ---")
    export_schedule_to_csv(physical_schedule, processed_df)
    
    log.info("\n--- FINAL DISPATCH PREVIEW ---")
    preview_count = 0
    for tail, route in physical_schedule.items():
        log.info(f"Aircraft [ {tail} ] assigned to route: {' -> '.join(route)}")
        preview_count += 1
        if preview_count >= 5: break
        
    log.info("\n--- Pipeline Execution Finished Successfully ---")

if __name__ == "__main__":
    main()