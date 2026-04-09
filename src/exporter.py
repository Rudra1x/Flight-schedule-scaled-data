# src/exporter.py
import pandas as pd
import os
import config
from logger import log

def export_schedule_to_csv(physical_schedule: dict, nodes_df: pd.DataFrame):
    """
    Translates the mathematical graph schedule back into a human-readable 
    operational format and exports it to CSV.
    """
    log.info("Translating math variables to operational schedule format...")
    
    operational_rows = []
    
    for tail, flight_chain in physical_schedule.items():
        # A variable to track sequence number for this specific aircraft's day
        sequence_num = 1 
        
        for flight_id in flight_chain:
            # Look up the actual data for this dummy flight_id
            flight_data = nodes_df[nodes_df['Unique_Flight_ID'] == flight_id].iloc[0]
            
            operational_rows.append({
                'Aircraft Registration': tail,
                'Routing Sequence': sequence_num,
                'Flight Number': flight_data['Flight Number'],
                'Date': flight_data['Departure Datetime'].strftime('%Y-%m-%d'),
                'Origin': flight_data['Board Point'],
                'Destination': flight_data['Off Point'],
                'STD (Scheduled Time of Departure)': flight_data['Departure Datetime'].strftime('%H:%M'),
                'STA (Scheduled Time of Arrival)': flight_data['Arrival Datetime'].strftime('%H:%M'),
                'Capacity': flight_data['Capacity']
            })
            
            sequence_num += 1
            
    # Convert list of dictionaries to DataFrame
    final_df = pd.DataFrame(operational_rows)
    
    # Sort chronologically by Aircraft and then by their sequence
    final_df = final_df.sort_values(by=['Aircraft Registration', 'Routing Sequence'])
    
    # Export to outputs folder
    output_path = os.path.join(config.OUTPUT_DIR, "Final_Operational_Schedule.csv")
    final_df.to_csv(output_path, index=False)
    
    log.info(f"SUCCESS: Human-readable operational schedule saved to: {output_path}")