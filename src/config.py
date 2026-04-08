# src/config.py
import os

# File Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_FILE = os.path.join(BASE_DIR, "data", "Synthetic_Indigo_Error_Free_2.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

# Solver Parameters
MIN_TAT_MINUTES = 35   # Minimum Turnaround Time
MAX_WAIT_MINUTES = 360 # Maximum ground wait time to bound the graph size

# Columns to drop (e.g., disruptions, as requested)
DROP_COLUMNS = ["Unnamed: 10"]
# Objective Function / Graph Weights
COST_PER_MINUTE_IDLE = 1.0  # Base penalty for turnaround time