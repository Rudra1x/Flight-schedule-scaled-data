# src/logger.py
import logging
import os
from datetime import datetime
import config

def setup_logger():
    # Ensure log directory exists
    os.makedirs(config.LOG_DIR, exist_ok=True)
    
    # Create a unique log filename for this run
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_file = os.path.join(config.LOG_DIR, f"pipeline_{timestamp}.log")
    
    # Create a custom logger
    logger = logging.getLogger("TailAssignmentSolver")
    logger.setLevel(logging.INFO)
    
    # Prevent adding multiple handlers if logger is called multiple times
    if not logger.handlers:
        # File Handler: Saves to our log file
        f_handler = logging.FileHandler(log_file)
        f_handler.setLevel(logging.INFO)
        
        # Console Handler: Prints to the terminal
        c_handler = logging.StreamHandler()
        c_handler.setLevel(logging.INFO)
        
        # Create formatting
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(module)s - %(message)s')
        f_handler.setFormatter(formatter)
        c_handler.setFormatter(formatter)
        
        # Add handlers to the logger
        logger.addHandler(f_handler)
        logger.addHandler(c_handler)
        
    return logger

# Expose a global logger instance
log = setup_logger()