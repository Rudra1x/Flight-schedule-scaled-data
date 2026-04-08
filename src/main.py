# src/main.py
import os
import config
from data_processor import load_and_clean_data, engineer_features
from graph_builder import generate_feasible_edges

def main():
    # Ensure output directory exists
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    
    # Step 1 & 2: Load, Clean, and Engineer
    raw_df = load_and_clean_data(config.DATA_FILE)
    processed_df = engineer_features(raw_df)
    
    # --- Diagnostic Data Analysis ---
    print("\n--- Fleet & Schedule Analysis ---")
    print(f"Total Scheduled Flights: {len(processed_df)}")
    print(f"Total Unique Aircraft Needed (Theoretical Max): {processed_df['Aircraft Registration'].nunique()}")
    
    unique_airports = set(processed_df['Board Point']).union(set(processed_df['Off Point']))
    print(f"Total Network Airports: {len(unique_airports)}")
    print("---------------------------------\n")
    
    # Step 3: Graph Edge Generation
    edges_df = generate_feasible_edges(processed_df)
    
    # Step 4: Save states for the next pipeline stage
    nodes_path = os.path.join(config.OUTPUT_DIR, "processed_nodes.csv")
    edges_path = os.path.join(config.OUTPUT_DIR, "feasible_edges.csv")
    
    processed_df.to_csv(nodes_path, index=False)
    edges_df.to_csv(edges_path, index=False)
    print(f"\nPipeline complete. Processed files saved to: {config.OUTPUT_DIR}")

if __name__ == "__main__":
    main()