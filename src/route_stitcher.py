# src/route_stitcher.py
import networkx as nx
from logger import log


def sanitize_chains(candidate_routes: list, original_graph: nx.DiGraph) -> list:
    """
    Split any internally cross-type chain into type-pure sub-chains.

    WHY THIS EXISTS:
    If the pipeline is run with cached QUBO results that pre-date our type
    enforcement in graph_builder, some chains will contain both NARROW and
    WIDE flights connected by cross-type edges that were valid under the old
    graph. This sanitizer detects those internal mismatches and cuts the chain
    at each type-boundary, producing multiple shorter type-pure sub-chains.

    This is a permanent safety net. Even if the cache is always fresh, running
    this costs O(total_flights) and guarantees type purity before anything
    downstream sees the chains.

    Example:
      Input:  [F1(N), F2(N), F3(W), F4(W), F5(N)]
      Output: [F1(N), F2(N)], [F3(W), F4(W)], [F5(N)]
    """
    type_attr = nx.get_node_attributes(original_graph, 'aircraft_type')

    sanitized = []
    cross_type_cuts = 0

    for route in candidate_routes:
        if len(route) <= 1:
            sanitized.append(route)
            continue

        current_chunk = [route[0]]
        current_type  = type_attr.get(route[0], 'NARROW')

        for fid in route[1:]:
            fid_type = type_attr.get(fid, 'NARROW')
            if fid_type == current_type:
                current_chunk.append(fid)
            else:
                # Type boundary — close current chunk, start new one
                sanitized.append(current_chunk)
                current_chunk = [fid]
                current_type  = fid_type
                cross_type_cuts += 1

        sanitized.append(current_chunk)

    if cross_type_cuts:
        log.warning(
            "Chain sanitizer: cut %d cross-type boundaries in cached routes. "
            "%d chains -> %d type-pure sub-chains. "
            "Set FORCE_PHASE_4=True and FORCE_PHASE_5=True to rebuild from scratch.",
            cross_type_cuts, len(candidate_routes), len(sanitized)
        )
    else:
        log.info(
            "Chain sanitizer: all %d chains are internally type-pure.",
            len(candidate_routes)
        )

    return sanitized


def build_and_repair_routes(selected_edges: list,
                            original_graph: nx.DiGraph) -> list:
    """
    Phase 5: Stitch QUBO results into continuous routes and repair conflicts.

    FIX 1 — KeyError guard on original_graph edge weight lookup.
    FIX 2 — Isolated node recovery (flights lost during repair).
    FIX 3 — Chain sanitizer call: splits any cross-type chains before returning.
             This protects downstream modules even if the QUBO cache is stale.
    """
    log.info("Starting Tail Path Construction and Global Repair...")

    stitched_graph = nx.DiGraph()
    stitched_graph.add_edges_from(selected_edges)
    conflicts_repaired = 0

    def safe_weight(u, v):
        data = original_graph.get_edge_data(u, v)
        return data['weight'] if data is not None else float('inf')

    # ── Repair outgoing conflicts ─────────────────────────────────────────
    for node in list(stitched_graph.nodes()):
        if stitched_graph.out_degree(node) > 1:
            out_edges = list(stitched_graph.out_edges(node))
            out_edges.sort(key=lambda e: safe_weight(e[0], e[1]))
            stitched_graph.remove_edges_from(out_edges[1:])
            conflicts_repaired += len(out_edges) - 1

    # ── Repair incoming conflicts ─────────────────────────────────────────
    for node in list(stitched_graph.nodes()):
        if stitched_graph.in_degree(node) > 1:
            in_edges = list(stitched_graph.in_edges(node))
            in_edges.sort(key=lambda e: safe_weight(e[0], e[1]))
            stitched_graph.remove_edges_from(in_edges[1:])
            conflicts_repaired += len(in_edges) - 1

    log.info("Repair complete: resolved %d conflicting assignments.", conflicts_repaired)

    # ── Extract linear routes ─────────────────────────────────────────────
    start_nodes = [
        n for n in stitched_graph.nodes()
        if stitched_graph.in_degree(n) == 0 and stitched_graph.out_degree(n) > 0
    ]

    candidate_routes = []
    for start_node in start_nodes:
        current = start_node
        route   = [current]
        while stitched_graph.out_degree(current) > 0:
            current = list(stitched_graph.successors(current))[0]
            route.append(current)
        candidate_routes.append(route)

    # ── Recover isolated nodes ────────────────────────────────────────────
    all_stitched  = set(stitched_graph.nodes())
    all_flights   = set(original_graph.nodes())
    never_selected = all_flights - all_stitched
    isolated_nodes = [
        n for n in stitched_graph.nodes()
        if stitched_graph.in_degree(n) == 0 and stitched_graph.out_degree(n) == 0
    ]

    single_chains = [[n] for n in isolated_nodes] + [[n] for n in never_selected]
    if isolated_nodes:
        log.warning("Recovered %d isolated flights as single-flight chains.", len(isolated_nodes))
    if never_selected:
        log.warning("Recovered %d never-selected flights as single-flight chains.", len(never_selected))

    candidate_routes.extend(single_chains)

    log.info(
        "Extracted %d multi-flight chains + %d single-flight chains = %d total.",
        len(candidate_routes) - len(single_chains),
        len(single_chains),
        len(candidate_routes)
    )

    # ── FIX 3: Sanitize cross-type chains before returning ────────────────
    candidate_routes = sanitize_chains(candidate_routes, original_graph)

    return candidate_routes