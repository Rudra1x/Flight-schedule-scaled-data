# src/route_stitcher.py
import networkx as nx
from logger import log

def build_and_repair_routes(selected_edges: list, original_graph: nx.DiGraph) -> list:
    """
    Stitches fragmented QUBO results into continuous routes and repairs conflicts.
    """
    log.info("Starting Tail Path Construction and Global Repair...")
    
    # 1. Build a new graph from the annealer's results
    stitched_graph = nx.DiGraph()
    stitched_graph.add_edges_from(selected_edges)
    
    initial_edges = stitched_graph.number_of_edges()
    conflicts_repaired = 0
    
    # 2. GLOBAL REPAIR: Fix Outgoing Conflicts (One plane trying to fly two flights)
    for node in list(stitched_graph.nodes()):
        if stitched_graph.out_degree(node) > 1:
            out_edges = list(stitched_graph.out_edges(node))
            
            # Sort competing edges by their original cost (lowest weight is best)
            # We fetch the weight from the original_graph
            out_edges.sort(key=lambda e: original_graph[e[0]][e[1]]['weight'])
            
            # Keep the first one (cheapest), remove the rest
            best_edge = out_edges[0]
            edges_to_remove = out_edges[1:]
            
            stitched_graph.remove_edges_from(edges_to_remove)
            conflicts_repaired += len(edges_to_remove)
            log.debug(f"Repaired Outgoing Conflict at {node}. Kept {best_edge[1]}")

    # 3. GLOBAL REPAIR: Fix Incoming Conflicts (Two planes trying to fly one flight)
    for node in list(stitched_graph.nodes()):
        if stitched_graph.in_degree(node) > 1:
            in_edges = list(stitched_graph.in_edges(node))
            
            in_edges.sort(key=lambda e: original_graph[e[0]][e[1]]['weight'])
            
            best_edge = in_edges[0]
            edges_to_remove = in_edges[1:]
            
            stitched_graph.remove_edges_from(edges_to_remove)
            conflicts_repaired += len(edges_to_remove)
            log.debug(f"Repaired Incoming Conflict at {node}. Kept {best_edge[0]}")

    log.info(f"Repair Complete. Resolved {conflicts_repaired} conflicting assignments.")
    
    # 4. PATH EXTRACTION: Find the linear routes
    # Start flights are nodes with 0 incoming edges but at least 1 outgoing edge
    start_nodes = [n for n in stitched_graph.nodes() if stitched_graph.in_degree(n) == 0 and stitched_graph.out_degree(n) > 0]
    
    candidate_routes = []
    
    for start_node in start_nodes:
        current_node = start_node
        route = [current_node]
        
        # Walk down the graph. Because we repaired it, out_degree is guaranteed to be 0 or 1.
        while stitched_graph.out_degree(current_node) > 0:
            # Get the single outgoing edge destination
            next_node = list(stitched_graph.out_edges(current_node))[0][1]
            route.append(next_node)
            current_node = next_node
            
        candidate_routes.append(route)
        
    # Also find isolated nodes (flights that lost their connections during repair or were never selected)
    # We will handle these later by assigning them to spare aircraft
    
    log.info(f"Extracted {len(candidate_routes)} continuous candidate tail routes.")
    return candidate_routes