# src/graph_builder.py
import pandas as pd
from datetime import timedelta
import config
import networkx as nx
from logger import log

def generate_feasible_edges(df: pd.DataFrame) -> pd.DataFrame:
    log.info("Executing Feasibility Filtering...")
    min_tat = timedelta(minutes=config.MIN_TAT_MINUTES)
    max_wait = timedelta(minutes=config.MAX_WAIT_MINUTES)
    
    feasible_edges = []
    
    # Group by Destination (Off Point) to find matching Origin (Board Point)
    for dest_airport, arriving_flights in df.groupby('Off Point'):
        departing_flights = df[df['Board Point'] == dest_airport]
        
        for _, arr_flight in arriving_flights.iterrows():
            # Filter departures strictly within our valid time window
            valid_deps = departing_flights[
                (departing_flights['Departure Datetime'] >= arr_flight['Arrival Datetime'] + min_tat) &
                (departing_flights['Departure Datetime'] <= arr_flight['Arrival Datetime'] + max_wait)
            ]
            
            for _, dep_flight in valid_deps.iterrows():
                tat_mins = (dep_flight['Departure Datetime'] - arr_flight['Arrival Datetime']).total_seconds() / 60.0
                
                feasible_edges.append({
                    'From_Flight': arr_flight['Unique_Flight_ID'],
                    'To_Flight': dep_flight['Unique_Flight_ID'],
                    'Connection_Airport': dest_airport,
                    'Turnaround_Time_mins': tat_mins,
                    # We can use TAT as a baseline "cost" weight for our graph later
                    'Weight': tat_mins 
                })

    edges_df = pd.DataFrame(feasible_edges)
    log.info(f"Reduced theoretical combinations to {len(edges_df)} feasible connections.")
    return edges_df


def build_directed_graph(nodes_df: pd.DataFrame, edges_df: pd.DataFrame) -> nx.DiGraph:
    """
    Converts the processed flights and feasible connections into a NetworkX Directed Graph.
    Nodes: Flights
    Edges: Valid turnarounds with cost weights
    """
    log.info("Constructing NetworkX Directed Graph...")
    G = nx.DiGraph()
    
    # 1. Add Nodes (Flights) along with their metadata
    for _, row in nodes_df.iterrows():
        G.add_node(
            row['Unique_Flight_ID'],
            departure=row['Departure Datetime'],
            arrival=row['Arrival Datetime'],
            origin=row['Board Point'],
            destination=row['Off Point'],
            capacity=row['Capacity']
        )
        
    # 2. Add Edges (Connections) with weights
    # We assign a cost based on the turnaround time. A tighter connection is cheaper.
    for _, row in edges_df.iterrows():
        tat_mins = row['Turnaround_Time_mins']
        cost = tat_mins * config.COST_PER_MINUTE_IDLE
        
        G.add_edge(
            row['From_Flight'],
            row['To_Flight'],
            turnaround_mins=tat_mins,
            weight=cost,
            airport=row['Connection_Airport']
        )
        
    log.info(f"Graph built successfully: {G.number_of_nodes()} Nodes, {G.number_of_edges()} Edges.")
    return G