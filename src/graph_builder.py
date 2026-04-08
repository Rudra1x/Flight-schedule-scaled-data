# src/graph_builder.py
import pandas as pd
from datetime import timedelta
import config

def generate_feasible_edges(df: pd.DataFrame) -> pd.DataFrame:
    print("Executing Feasibility Filtering...")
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
    print(f"Reduced theoretical combinations to {len(edges_df)} feasible connections.")
    return edges_df