# src/data_processor.py
import pandas as pd
from datetime import timedelta
import config
from logger import log


# ── Columns that MUST be present and non-null ─────────────────────────────
REQUIRED_COLUMNS = [
    'Aircraft Registration',
    'Flight Date',
    'Board Point',
    'Off Point',
    'Flight Number',
    'Start Time',
    'End Time',
    'Capacity',
    'Config',
]


def load_and_clean_data(filepath: str) -> pd.DataFrame:
    """
    Phase 1a: Load CSV and drop junk columns.

    FIX — Input Validation:
    Instead of silently continuing with bad data, we immediately check
    for required columns and null values and raise descriptive errors.
    A crash with a clear message here is infinitely better than a silent
    KeyError 40 minutes later inside the QUBO solver.
    """
    log.info(f"Loading data from: {filepath}")
    df = pd.read_csv(filepath)

    # Drop known junk columns (disruption notes kept for future use)
    for col in config.DROP_COLUMNS:
        if col in df.columns:
            df = df.drop(columns=[col])

    # ── Validation gate 1: required columns ──────────────────────────────
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Input CSV is missing required columns: {missing_cols}\n"
            f"Found columns: {list(df.columns)}"
        )
    log.info("Required column check passed.")

    # ── Validation gate 2: no nulls in critical fields ────────────────────
    null_counts = df[REQUIRED_COLUMNS].isnull().sum()
    nulls_found = null_counts[null_counts > 0]
    if not nulls_found.empty:
        raise ValueError(
            f"Null values found in critical columns:\n{nulls_found}\n"
            f"Please fix the source data before re-running."
        )
    log.info("Null value check passed.")

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Phase 1b: Build datetime objects, overnight flag, unique IDs,
    and the new Aircraft_Type column.

    FIX — Aircraft Type Tagging:
    We discovered two distinct aircraft types in the data:
      - E Class   (180 seats): 1,748 flights
      - J/E Class (220 seats):   372 flights
    Each tail flies exclusively one type. We encode this as 'Aircraft_Type'
    ('NARROW' or 'WIDE') so the graph builder, tail assigner, and LNS can
    enforce type compatibility and prevent a 180-seat tail being assigned
    a 220-seat slot after sandwiching.

    FIX — Logical Validation:
    After computing datetimes we assert that no flight has:
      - Arrival <= Departure  (zero or negative duration)
      - Board Point == Off Point (self-loop — creates invalid graph edges)
    """
    log.info("Engineering datetime features, unique flight IDs, and aircraft type...")

    # ── Datetime construction ─────────────────────────────────────────────
    df = df.copy()
    df['Departure Datetime'] = pd.to_datetime(
        df['Flight Date'] + ' ' + df['Start Time']
    )
    df['Arrival Datetime'] = pd.to_datetime(
        df['Flight Date'] + ' ' + df['End Time']
    )

    # Handle overnight flights (arrival earlier in clock-time than departure)
    overnight_mask = df['Arrival Datetime'] < df['Departure Datetime']
    df.loc[overnight_mask, 'Arrival Datetime'] += timedelta(days=1)
    if overnight_mask.sum():
        log.info(f"Corrected {overnight_mask.sum()} overnight flight(s).")

    # ── Validation gate 3: positive flight duration ───────────────────────
    duration_mins = (
        df['Arrival Datetime'] - df['Departure Datetime']
    ).dt.total_seconds() / 60
    bad_duration = df[duration_mins <= 0]
    if not bad_duration.empty:
        raise ValueError(
            f"{len(bad_duration)} flight(s) have zero or negative duration:\n"
            f"{bad_duration[['Flight Number','Board Point','Off Point','Start Time','End Time']]}"
        )

    # ── Validation gate 4: no self-loops ─────────────────────────────────
    selfloops = df[df['Board Point'] == df['Off Point']]
    if not selfloops.empty:
        raise ValueError(
            f"{len(selfloops)} flight(s) depart and arrive at the same airport:\n"
            f"{selfloops[['Flight Number','Board Point','Off Point']]}"
        )

    # ── Unique Flight ID ──────────────────────────────────────────────────
    # Format: F{dataframe_index}_{FlightNumber}
    # The dataframe index prefix guarantees uniqueness even if two flights
    # share the same flight number (codeshares, re-uses across dates, etc.)
    df['Unique_Flight_ID'] = (
        'F' + df.index.astype(str) + '_' + df['Flight Number'].astype(str)
    )

    # ── Aircraft Type encoding ────────────────────────────────────────────
    # Map Config strings to simple type codes used throughout the pipeline.
    # Add new aircraft types here when the fleet changes.
    TYPE_MAP = {
        'E Class':      'NARROW',   # 180-seat A320
        'J / E Class':  'WIDE',     # 220-seat A321 / widebody config
    }
    df['Aircraft_Type'] = df['Config'].map(TYPE_MAP)

    unknown_configs = df[df['Aircraft_Type'].isnull()]['Config'].unique()
    if len(unknown_configs):
        log.warning(
            f"Unknown Config values — defaulting to 'NARROW': {unknown_configs}"
        )
        df['Aircraft_Type'] = df['Aircraft_Type'].fillna('NARROW')

    # ── Summary log ──────────────────────────────────────────────────────
    log.info(f"Total flights loaded: {len(df)}")
    for atype, cnt in df['Aircraft_Type'].value_counts().items():
        log.info(f"  {atype}: {cnt} flights")
    log.info(
        f"Fleet: {df['Aircraft Registration'].nunique()} unique tails | "
        f"Airports: {df['Board Point'].nunique()} | "
        f"Date: {df['Flight Date'].iloc[0]}"
    )

    return df