# src/qubo_builder.py
import dimod
import networkx as nx
import neal
from logger import log

def build_cluster_bqm(cluster_graph: nx.DiGraph):
    """
    Translates a flight connection graph into a Binary Quadratic Model (BQM).
    """
    # Initialize an empty Binary model
    bqm = dimod.BinaryQuadraticModel('BINARY')
    
    # --- TRAP 1 & 2 AVOIDANCE: Dynamic Penalty P ---
    max_cost = 0.0
    for u, v, data in cluster_graph.edges(data=True):
        if data['weight'] > max_cost:
            max_cost = data['weight']
            
    # Penalty is 1.5x the max cost to ensure constraints are respected without creating cliffs
    P = max_cost * 1.5 if max_cost > 0 else 100.0
    
    # --- ADD OBJECTIVE (Linear Costs) ---
    for u, v, data in cluster_graph.edges(data=True):
        var_name = f"x_{u}_{v}"
        bqm.add_variable(var_name, data['weight'])
        
    # --- ADD CONSTRAINTS (Quadratic Penalties) ---
    for node in cluster_graph.nodes():
        in_edges = list(cluster_graph.in_edges(node))
        out_edges = list(cluster_graph.out_edges(node))
        
        # 1. INCOMING CONSTRAINT: sum(x_incoming) == 1
        in_vars = [f"x_{u}_{v}" for u, v in in_edges]
        
        # TRAP 3 AVOIDANCE: Edge-Effect Boundary Dummy Variables
        if len(in_vars) == 0:
            dummy_in = f"dummy_in_{node}"
            bqm.add_variable(dummy_in, 0.0)  # Free to use dummy
            in_vars.append(dummy_in)
            
        # Add constraint: (sum_i(x_i) - 1)^2 * P
        bqm.add_linear_equality_constraint(
            [(var, 1.0) for var in in_vars],
            constant=-1.0,
            lagrange_multiplier=P
        )
        
        # 2. OUTGOING CONSTRAINT: sum(x_outgoing) == 1
        out_vars = [f"x_{u}_{v}" for u, v in out_edges]
        
        if len(out_vars) == 0:
            dummy_out = f"dummy_out_{node}"
            bqm.add_variable(dummy_out, 0.0)
            out_vars.append(dummy_out)
            
        bqm.add_linear_equality_constraint(
            [(var, 1.0) for var in out_vars],
            constant=-1.0,
            lagrange_multiplier=P
        )
        
    return bqm, P

def solve_bqm(bqm: dimod.BinaryQuadraticModel, num_reads=100):
    """
    Solves the BQM using Neal's Simulated Annealing.
    """
    sampler = neal.SimulatedAnnealingSampler()
    # num_reads is how many times we run the annealing process (like epochs)
    sampleset = sampler.sample(bqm, num_reads=num_reads)
    
    # Get the best solution found
    best_sample = sampleset.first.sample
    energy = sampleset.first.energy
    
    # Extract only the selected connections (where variable == 1)
    # Ignore dummy variables for the final route extraction
    selected_edges = []
    for var, value in best_sample.items():
        if value == 1.0 and var.startswith("x_"):
            # var looks like "x_F1_F2", split to get [F1, F2]
            parts = var.split('_')
            u, v = parts[1] + "_" + parts[2], parts[3] + "_" + parts[4]
            selected_edges.append((u, v))
            
    return selected_edges, energy