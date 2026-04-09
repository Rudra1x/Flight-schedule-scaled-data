import os
from datetime import datetime

# File Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_FILE = os.path.join(BASE_DIR, "data", "Synthetic_Indigo_Error_Free_2.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
LOG_DIR = os.path.join(BASE_DIR, "logs") # New: Log directory

# Solver Parameters
MIN_TAT_MINUTES = 35
MAX_WAIT_MINUTES = 720

# Objective Function / Graph Weights
COST_PER_MINUTE_IDLE = 1.0

# Decomposition Parameters
WINDOW_SIZE_HOURS = 6.0
OVERLAP_HOURS = 1.5

# Columns to drop
DROP_COLUMNS = ["Unnamed: 10"]