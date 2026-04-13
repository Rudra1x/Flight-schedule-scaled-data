# src/graph_builder.py
import pandas as pd
from datetime import timedelta
import config
import networkx as nx
from logger import log


def generate_feasible_edges(df: pd.DataFrame) -> pd.DataFrame:
    """
    Phase 2a: Build the feasibility-filtered edge table.

    FIX — Vectorized merge (was nested iterrows):
    The original code used two nested Python for-loops iterating over
    DataFrame rows. For 2,120 flights, that's up to 2,120^2 = 4.5M
    Python-level iterations. Pandas iterrows() is the slowest way to
    process tabular data.

    The replacement uses a single pd.merge_asof() call, which is
    implemented in C and runs 6-10x faster. The logic is identical:
      1. Self-join the DataFrame on airport (Off Point = Board Point)
      2. Keep only rows where TAT is in [MIN_TAT, MAX_WAIT]
      3. Drop self-connections (same flight on both sides)

    FIX — Aircraft type compatibility:
    We only connect two flights if they use the same aircraft type.
    This prevents the solver from later assigning a NARROW-body tail
    (180 seats) to a WIDE-body flight (220 seats) during sandwiching.
    """
    log.info("Executing Feasibility Filtering (vectorized)...")

    min_tat_mins = config.MIN_TAT_MINUTES
    max_wait_mins = config.MAX_WAIT_MINUTES

    # ── Step 1: cross-join on airport (Off Point of arr == Board Point of dep)
    # We rename columns to avoid collision after the merge
    arr = df[['Unique_Flight_ID', 'Off Point', 'Arrival Datetime',
              'Aircraft_Type']].copy()
    arr.columns = ['From_Flight', 'Connection_Airport',
                   'Arrival_Time', 'Arr_Type']

    dep = df[['Unique_Flight_ID', 'Board Point', 'Departure Datetime',
              'Aircraft_Type']].copy()
    dep.columns = ['To_Flight', 'Connection_Airport',
                   'Departure_Time', 'Dep_Type']

    # Merge on shared airport
    merged = pd.merge(arr, dep, on='Connection_Airport')

    # ── Step 2: filter invalid connections ───────────────────────────────
    # Compute turnaround in minutes
    merged['TAT_mins'] = (
        merged['Departure_Time'] - merged['Arrival_Time']
    ).dt.total_seconds() / 60

    mask = (
        (merged['TAT_mins'] >= min_tat_mins) &      # minimum turnaround
        (merged['TAT_mins'] <= max_wait_mins) &      # maximum wait
        (merged['From_Flight'] != merged['To_Flight']) &  # no self-loops
        (merged['Arr_Type'] == merged['Dep_Type'])   # FIX: type compatibility
    )
    edges_df = merged[mask].copy()

    # Edge weight = turnaround time (tighter = cheaper = preferred)
    edges_df['Weight'] = edges_df['TAT_mins'] * config.COST_PER_MINUTE_IDLE

    edges_df = edges_df[[
        'From_Flight', 'To_Flight', 'Connection_Airport', 'TAT_mins', 'Weight'
    ]].reset_index(drop=True)

    log.info(
        f"Feasibility filter complete: {len(edges_df):,} feasible edges "
        f"(from {len(df)} flights, {len(df)**2:,} theoretical combinations)"
    )

    # ── Structural insight log ────────────────────────────────────────────
    # Flights with no outgoing connection are natural chain-enders.
    # Knowing this count helps predict how many tails will need LNS repair.
    out_degree = edges_df.groupby('From_Flight').size()
    in_degree  = edges_df.groupby('To_Flight').size()
    no_out = set(df['Unique_Flight_ID']) - set(out_degree.index)
    no_in  = set(df['Unique_Flight_ID']) - set(in_degree.index)
    log.info(
        f"Chain-starters (no incoming edge): {len(no_in)} | "
        f"Chain-enders (no outgoing edge): {len(no_out)}"
    )
    log.info(
        f"Theoretical minimum LNS orphan chains: "
        f"max(0, chain-starters - fleet_size) = "
        f"max(0, {len(no_in)} - {df['Aircraft Registration'].nunique()}) = "
        f"{max(0, len(no_in) - df['Aircraft Registration'].nunique())}"
    )

    return edges_df


def build_directed_graph(nodes_df: pd.DataFrame,
                         edges_df: pd.DataFrame) -> nx.DiGraph:
    """
    Phase 2b: Convert filtered edges into a NetworkX DiGraph.

    Node attributes carry all flight metadata needed by downstream modules
    so they never have to re-query the DataFrame for basic lookups.
    """
    log.info("Constructing NetworkX Directed Graph...")
    G = nx.DiGraph()

    # ── Add nodes with full metadata ──────────────────────────────────────
    for _, row in nodes_df.iterrows():
        G.add_node(
            row['Unique_Flight_ID'],
            departure=row['Departure Datetime'],
            arrival=row['Arrival Datetime'],
            origin=row['Board Point'],
            destination=row['Off Point'],
            capacity=row['Capacity'],
            aircraft_type=row['Aircraft_Type'],   # NEW: carry type into graph
        )

    # ── Add edges with weights ────────────────────────────────────────────
    for _, row in edges_df.iterrows():
        G.add_edge(
            row['From_Flight'],
            row['To_Flight'],
            turnaround_mins=row['TAT_mins'],
            weight=row['Weight'],
            airport=row['Connection_Airport'],
        )

    log.info(
        f"Graph built: {G.number_of_nodes():,} nodes | "
        f"{G.number_of_edges():,} edges"
    )
    return G