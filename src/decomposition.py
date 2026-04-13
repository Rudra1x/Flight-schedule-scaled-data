# src/decomposition.py
import networkx as nx
from datetime import timedelta
from logger import log
try:
    import community as community_louvain
except ImportError:
    raise ImportError("Please install the Louvain library: pip install python-louvain")

import config


def create_time_windows(G: nx.DiGraph) -> list:
    """
    Slice the global graph into overlapping chronological time windows.
    No change here — windows are still 6-hour with 1.5-hour overlap.
    """
    log.info(
        "Slicing graph into %.1f-hour windows with %.1f-hour overlaps...",
        config.WINDOW_SIZE_HOURS, config.OVERLAP_HOURS
    )

    all_times = []
    for _, data in G.nodes(data=True):
        all_times.extend([data['departure'], data['arrival']])

    start_time = min(all_times)
    end_time   = max(all_times)

    windows     = []
    window_id   = 1
    step_size   = timedelta(hours=(config.WINDOW_SIZE_HOURS - config.OVERLAP_HOURS))
    window_dur  = timedelta(hours=config.WINDOW_SIZE_HOURS)
    current_start = start_time

    while current_start < end_time:
        current_end  = current_start + window_dur
        window_nodes = [
            n for n, d in G.nodes(data=True)
            if (current_start <= d['departure'] < current_end)
            or (current_start <= d['arrival']   < current_end)
        ]
        sub_g = G.subgraph(window_nodes).copy()
        if sub_g.number_of_nodes() > 0:
            windows.append({
                'window_id': window_id,
                'start':     current_start,
                'end':       current_end,
                'graph':     sub_g,
            })
            window_id += 1
        current_start += step_size

    log.info("Created %d overlapping time windows.", len(windows))
    return windows


def _louvain_on_subgraph(sub_g: nx.DiGraph, window_id: int,
                          aircraft_type: str, cluster_id_offset: int) -> list:
    """
    Run Louvain on a single type-pure directed subgraph.
    Returns a list of cluster dicts with unique cluster_ids.

    WHY WE SPLIT BY TYPE BEFORE LOUVAIN:
    Louvain groups nodes by graph density (modularity maximisation).
    It has no concept of aircraft type. If NARROW and WIDE flights share
    a time window, Louvain freely clusters them together because they share
    feasible edges (same airport, valid TAT). The QUBO then selects those
    cross-type edges. Our sanitizer then has to cut them — turning 1 chain
    into 2 orphan fragments, doubling downstream repair work.

    Splitting by type first means Louvain only ever sees same-type nodes
    and same-type edges. Cross-type clusters become structurally impossible.
    The sanitizer will find zero cuts on properly-built clusters.
    """
    if sub_g.number_of_nodes() == 0:
        return []

    # Louvain requires undirected graph for modularity calculation
    undirected = sub_g.to_undirected()
    partition  = community_louvain.best_partition(undirected, weight='weight')

    # Group nodes by community
    communities: dict = {}
    for node, comm_id in partition.items():
        communities.setdefault(comm_id, []).append(node)

    clusters = []
    for local_id, nodes in communities.items():
        cluster_subgraph = sub_g.subgraph(nodes).copy()
        if cluster_subgraph.number_of_nodes() < 2:
            continue   # Skip singletons — nothing to solve
        clusters.append({
            'window_id':     window_id,
            'cluster_id':    cluster_id_offset + local_id,
            'aircraft_type': aircraft_type,
            'graph':         cluster_subgraph,
        })

    return clusters


def partition_with_louvain(window_dict: dict) -> list:
    """
    Apply Louvain community detection to create QUBO-ready clusters.

    THE KEY FIX — Type-segregated clustering:
    Before this fix, Louvain ran on the full mixed-type window graph.
    NARROW and WIDE flights were freely grouped together based on graph
    density, producing clusters with cross-type edges. The QUBO selected
    those edges. Our route_stitcher sanitizer then cut 443 such boundaries
    in the last run, turning 572 chains into 1,015 fragments — nearly
    doubling the orphan load entering combine_fragments and LNS.

    After this fix:
    1. Split the window graph into NARROW-only and WIDE-only subgraphs.
       This is valid because graph_builder already removed all cross-type
       edges — every remaining edge connects two same-type flights.
    2. Run Louvain independently on each type subgraph.
    3. Return the merged cluster list.

    Result: every cluster is internally type-pure by construction.
    The QUBO can never select a cross-type edge because none exist in the
    cluster graph it receives. The sanitizer will find zero cuts.
    """
    window_graph = window_dict['graph']
    window_id    = window_dict['window_id']

    # ── Step 1: Separate nodes by aircraft_type ───────────────────────────
    # graph_builder stores aircraft_type as a node attribute.
    # Since all edges in the graph are already same-type (graph_builder
    # filters them), splitting nodes by type automatically splits edges too.
    narrow_nodes = [
        n for n, d in window_graph.nodes(data=True)
        if d.get('aircraft_type', 'NARROW') == 'NARROW'
    ]
    wide_nodes = [
        n for n, d in window_graph.nodes(data=True)
        if d.get('aircraft_type', 'NARROW') == 'WIDE'
    ]

    narrow_subg = window_graph.subgraph(narrow_nodes).copy()
    wide_subg   = window_graph.subgraph(wide_nodes).copy()

    log.debug(
        "  Window %d: %d NARROW nodes, %d WIDE nodes",
        window_id, len(narrow_nodes), len(wide_nodes)
    )

    # ── Step 2: Run Louvain on each type separately ───────────────────────
    # Use an offset for WIDE cluster IDs so they never collide with NARROW IDs.
    # NARROW gets IDs 0–499, WIDE gets IDs 500–999.
    narrow_clusters = _louvain_on_subgraph(
        narrow_subg, window_id, 'NARROW', cluster_id_offset=0
    )
    wide_clusters = _louvain_on_subgraph(
        wide_subg, window_id, 'WIDE', cluster_id_offset=500
    )

    all_clusters = narrow_clusters + wide_clusters

    # Validate: confirm no cluster has mixed types (safety assertion)
    mixed = 0
    for c in all_clusters:
        types = set(
            c['graph'].nodes[n].get('aircraft_type', 'NARROW')
            for n in c['graph'].nodes()
        )
        if len(types) > 1:
            mixed += 1

    if mixed:
        log.error(
            "Window %d: %d clusters still have mixed types after segregation! "
            "Check graph_builder type enforcement.",
            window_id, mixed
        )
    else:
        log.debug(
            "Window %d: all %d clusters are type-pure.",
            window_id, len(all_clusters)
        )

    return all_clusters