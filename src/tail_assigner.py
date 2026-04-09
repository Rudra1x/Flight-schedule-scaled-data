# src/tail_assigner.py
import pandas as pd
import numpy as np
from scipy.optimize import linear_sum_assignment
from logger import log

def combine_fragments(candidate_routes: list, nodes_df: pd.DataFrame) -> list:
    """
    Greedily merges disconnected route fragments into full-day schedules 
    by matching ending airports and times.
    """
    log.info("Running Fragment Combiner to condense routes...")
    
    # 1. Extract metadata for all route fragments
    routes_meta = []
    for idx, route in enumerate(candidate_routes):
        first_flight = route[0]
        last_flight = route[-1]
        
        start_row = nodes_df[nodes_df['Unique_Flight_ID'] == first_flight].iloc[0]
        end_row = nodes_df[nodes_df['Unique_Flight_ID'] == last_flight].iloc[0]
        
        routes_meta.append({
            'id': idx,
            'chain': route,
            'start_apt': start_row['Board Point'],
            'start_time': start_row['Departure Datetime'],
            'end_apt': end_row['Off Point'],
            'end_time': end_row['Arrival Datetime']
        })
        
    # 2. Sort chronologically by start time to ensure natural operational flow
    routes_meta.sort(key=lambda x: x['start_time'])
    
    combined_routes = []
    used_ids = set()
    
    for current_route in routes_meta:
        if current_route['id'] in used_ids:
            continue
            
        active_chain = current_route['chain'].copy()
        current_end_apt = current_route['end_apt']
        current_end_time = current_route['end_time']
        used_ids.add(current_route['id'])
        
        # 3. Look forward in time for a fragment to attach
        for next_route in routes_meta:
            if next_route['id'] in used_ids:
                continue
                
            # Check Physical Continuity: Does it start where we ended? Is it after our arrival time?
            if next_route['start_apt'] == current_end_apt and next_route['start_time'] >= current_end_time:
                # Merge them!
                active_chain.extend(next_route['chain'])
                current_end_apt = next_route['end_apt']
                current_end_time = next_route['end_time']
                used_ids.add(next_route['id'])
                
        combined_routes.append(active_chain)
        
    log.info(f"Condensed {len(candidate_routes)} fragments into {len(combined_routes)} full-day routes.")
    return combined_routes


def assign_physical_tails(candidate_routes: list, nodes_df: pd.DataFrame):
    """
    Maps abstract flight routes to physical aircraft registrations.
    Returns: (final_schedule, unassigned_route_chains)
    """
    log.info("Starting Final Tail Assignment Phase...")
    
    # 1. Run the Combiner to condense fragments
    condensed_routes = combine_fragments(candidate_routes, nodes_df)
    
    available_tails = nodes_df['Aircraft Registration'].unique().tolist()
    log.info(f"Fleet available: {len(available_tails)} physical aircraft.")
    
    route_details = []
    for idx, route in enumerate(condensed_routes):
        first_flight = route[0]
        origin = nodes_df[nodes_df['Unique_Flight_ID'] == first_flight]['Board Point'].values[0]
        route_details.append({
            'route_id': f"Route_{idx+1}",
            'start_airport': origin,
            'flight_chain': route
        })
        
    num_routes = len(route_details)
    num_tails = len(available_tails)
    cost_matrix = np.zeros((num_routes, num_tails))
    
    for i in range(num_routes):
        for j in range(num_tails):
            cost_matrix[i, j] = 10 

    log.info("Running Linear Sum Assignment solver...")
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    
    final_schedule = {}
    assigned_route_indices = set(row_ind)
    
    # Track the routes that actually got a tail
    for idx, route_idx in enumerate(row_ind):
        tail_idx = col_ind[idx]
        assigned_tail = available_tails[tail_idx]
        final_schedule[assigned_tail] = route_details[route_idx]['flight_chain']
        
    # NEW: Capture the full flight chains for the orphans (the 123 routes)
    unassigned_route_chains = []
    for i in range(num_routes):
        if i not in assigned_route_indices:
            unassigned_route_chains.append(route_details[i]['flight_chain'])
            
    if unassigned_route_chains:
        log.warning(f"{len(unassigned_route_chains)} routes could not be assigned to a physical tail.")
        
    log.info(f"Successfully assigned {len(final_schedule)} physical aircraft to daily routes.")
    
    # CRITICAL FIX: Return a tuple of TWO items
    return final_schedule, unassigned_route_chains