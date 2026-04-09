# src/data_processor.py
import pandas as pd
from datetime import timedelta
import config
from logger import log
def load_and_clean_data(filepath: str) -> pd.DataFrame:
    log.info(f"Loading data from: {filepath}")
    df = pd.read_csv(filepath)
    
    # Drop unwanted columns like the disruption column
    for col in config.DROP_COLUMNS:
        if col in df.columns:
            df = df.drop(columns=[col])
            
    return df

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    log.info("Engineering datetime features and unique Flight IDs...")
    
    # Create proper datetime objects
    df['Departure Datetime'] = pd.to_datetime(df['Flight Date'] + ' ' + df['Start Time'])
    df['Arrival Datetime'] = pd.to_datetime(df['Flight Date'] + ' ' + df['End Time'])
    
    # Handle overnight flights (where arrival time is earlier in the day than departure)
    mask_overnight = df['Arrival Datetime'] < df['Departure Datetime']
    df.loc[mask_overnight, 'Arrival Datetime'] += timedelta(days=1)
    
    # Create a Unique Flight ID combining index and Flight Number
    df['Unique_Flight_ID'] = 'F' + df.index.astype(str) + '_' + df['Flight Number'].astype(str)
    
    return df