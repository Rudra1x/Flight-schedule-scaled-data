# src/tail_assigner.py
import pandas as pd
import numpy as np
from scipy.optimize import linear_sum_assignment
from logger import log

def combine_fragments(candidate_routes: list, nodes_df: pd.DataFrame) -> list:
    """ Greedily merges disconnected route fragments by matching ending airports and times. """
    log.info("Running Fragment Combiner to condense routes...")
    
    routes_meta = []
    for idx, route in enumerate(candidate_routes):
        first_row = nodes_df[nodes_df['Unique_Flight_ID'] == route[0]].iloc[0]
        last_row = nodes_df[nodes_df['Unique_Flight_ID'] == route[-1]].iloc[0]
        
        routes_meta.append({
            'id': idx, 'chain': route,
            'start_apt': first_row['Board Point'], 'start_time': first_row['Departure Datetime'],
            'end_apt': last_row['Off Point'], 'end_time': last_row['Arrival Datetime'],
            'type': first_row.get('Aircraft_Type', 'NARROW')
        })
        
    routes_meta.sort(key=lambda x: x['start_time'])
    combined_routes, used_ids = [], set()
    
    for current in routes_meta:
        if current['id'] in used_ids: continue
        active_chain, current_end_apt, current_end_time = current['chain'].copy(), current['end_apt'], current['end_time']
        used_ids.add(current['id'])
        
        for next_route in routes_meta:
            if next_route['id'] in used_ids: continue
            if next_route['type'] != current['type']: continue # MUST MATCH TYPE
            
            if next_route['start_apt'] == current_end_apt and next_route['start_time'] >= current_end_time:
                active_chain.extend(next_route['chain'])
                current_end_apt, current_end_time = next_route['end_apt'], next_route['end_time']
                used_ids.add(next_route['id'])
                
        combined_routes.append(active_chain)
        
    log.info(f"Condensed {len(candidate_routes)} fragments into {len(combined_routes)} full-day routes.")
    return combined_routes


# --- Update inside src/tail_assigner.py ---

def assign_physical_tails(candidate_routes: list, nodes_df: pd.DataFrame):
    """ PURE QUANTUM: Maps QUBO routes directly to physical tails (Type-Aware). """
    log.info("Starting PURE QUANTUM Tail Assignment Phase...")
    
    condensed_routes = combine_fragments(candidate_routes, nodes_df)
    available_tails = nodes_df['Aircraft Registration'].unique().tolist()
    
    # 1. NEW: Map every physical tail to its true Aircraft Type
    tail_types = {}
    for _, row in nodes_df.iterrows():
        # Build a dictionary of what type of plane each registration is
        tail_types[row['Aircraft Registration']] = row.get('Aircraft_Type', 'NARROW')
        
    route_details = []
    for idx, route in enumerate(condensed_routes):
        first_flight = route[0]
        first_row = nodes_df[nodes_df['Unique_Flight_ID'] == first_flight].iloc[0]
        route_details.append({
            'route_id': f"Route_{idx}",
            'type': first_row.get('Aircraft_Type', 'NARROW'), # Save the route's required type
            'flight_chain': route
        })
        
    num_routes, num_tails = len(route_details), len(available_tails)
    cost_matrix = np.zeros((num_routes, num_tails))
    
    # 2. NEW: The Type-Aware Cost Matrix
    for i in range(num_routes):
        route_type = route_details[i]['type']
        for j in range(num_tails):
            tail_id = available_tails[j]
            physical_tail_type = tail_types[tail_id]
            
            # If the QUBO route needs a WIDE plane, but this physical plane is NARROW
            if route_type != physical_tail_type:
                cost_matrix[i, j] = 99999.0  # Massive penalty! Forbid this match.
            else:
                cost_matrix[i, j] = 10.0     # Perfect match. Normal cost.
            
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    
    final_schedule, unassigned_chains = {}, []
    assigned_route_indices = set(row_ind)
    
    for idx, route_idx in enumerate(row_ind):
        assigned_tail = available_tails[col_ind[idx]]
        final_schedule[assigned_tail] = route_details[route_idx]['flight_chain']
        
    for i in range(num_routes):
        if i not in assigned_route_indices:
            unassigned_chains.append(route_details[i]['flight_chain'])
            
    if unassigned_chains:
        log.warning(f"QUANTUM ORPHANS: {len(unassigned_chains)} routes could not fit into the 350-plane fleet.")
        
    log.info(f"Successfully mapped {len(final_schedule)} QUBO routes to physical aircraft.")
    return final_schedule, unassigned_chains