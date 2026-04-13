# src/main.py
import os
import pickle
import config
import networkx as nx
from logger import log
from data_processor import load_and_clean_data, engineer_features
from graph_builder import generate_feasible_edges, build_directed_graph
from decomposition import create_time_windows, partition_with_louvain
from qubo_builder import build_cluster_bqm, solve_bqm
from route_stitcher import sanitize_chains
from tail_assigner import assign_physical_tails
from iterative_optimizer import run_iterative_improvement
from exporter import export_schedule_to_csv

# ── Checkpoint flags ──
FORCE_PHASE_1 = True
FORCE_PHASE_3 = True
FORCE_PHASE_4 = True  # MUST BE TRUE TO RUN THE MATH
FORCE_PHASE_5 = True  

def main():
    log.info("============================================================")
    log.info("  PURE QUANTUM Tail Assignment Pipeline")
    log.info("============================================================")
    
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    raw_df = load_and_clean_data(config.DATA_FILE)
    processed_df = engineer_features(raw_df)
    edges_df = generate_feasible_edges(processed_df)
    flight_graph = build_directed_graph(processed_df, edges_df)
    
    time_windows = create_time_windows(flight_graph)
    all_qubo_clusters = []
    for tw in time_windows: all_qubo_clusters.extend(partition_with_louvain(tw))

    log.info("Phase 4: PURE QUBO annealing...")
    optimized_sub_routes = []
    for cluster in all_qubo_clusters:
        if cluster['graph'].number_of_nodes() < 2: continue
        bqm, penalty, registry = build_cluster_bqm(cluster['graph'])
        selected_edges, _ = solve_bqm(bqm, registry, num_reads=100)
        optimized_sub_routes.extend(selected_edges)

    log.info("Phase 5: Route Stitching...")
    # Basic stitcher logic
    stitched_graph = nx.DiGraph()
    stitched_graph.add_edges_from(optimized_sub_routes)
    candidate_routes = []
    start_nodes = [n for n in stitched_graph.nodes() if stitched_graph.in_degree(n) == 0]
    for start_node in start_nodes:
        route = [start_node]
        curr = start_node
        while stitched_graph.out_degree(curr) > 0:
            curr = list(stitched_graph.successors(curr))[0]
            route.append(curr)
        candidate_routes.append(route)
        
    all_flights = set(flight_graph.nodes())
    stitched_flights = set(stitched_graph.nodes())
    isolated = [[n] for n in all_flights - stitched_flights]
    candidate_routes.extend(isolated)
    
    safe_chains = sanitize_chains(candidate_routes, flight_graph)

    log.info("Phase 11: PURE QUANTUM Tail Assignment...")
    physical_schedule, unassigned_routes = assign_physical_tails(safe_chains, processed_df)

    if unassigned_routes:
        log.info("Phase 13: Rescuing orphans with LNS...")
        physical_schedule = run_iterative_improvement(physical_schedule, unassigned_routes, processed_df)

    log.info("Final Step: Exporting schedule...")
    export_schedule_to_csv(physical_schedule, processed_df)
    log.info("Pipeline Execution Finished Successfully")

if __name__ == "__main__":
    main()