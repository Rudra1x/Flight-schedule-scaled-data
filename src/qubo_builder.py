# src/qubo_builder.py
import dimod
import networkx as nx
import neal
from logger import log

try:
    import greedy
except ImportError:
    raise ImportError("Please install the greedy sampler: pip install dwave-greedy")

def build_cluster_bqm(cluster_graph: nx.DiGraph):
    """
    Translate a flight cluster into a Binary Quadratic Model (BQM).
    PURE QUANTUM MODE: Massive aircraft activation penalty to force continuity.
    """
    bqm = dimod.BinaryQuadraticModel('BINARY')
    
    max_cost = 0.0
    for u, v, data in cluster_graph.edges(data=True):
        if data['weight'] > max_cost:
            max_cost = data['weight']
            
    P = max_cost * 1.5 if max_cost > 0 else 100.0
    
    # ── THE QUANTUM FORCE ───────────────────────────────────────────────
    # 10,000 penalty makes breaking a route mathematically devastating.
    AIRCRAFT_ACTIVATION_COST = 10000.0 
    
    registry = {}
    
    for u, v, data in cluster_graph.edges(data=True):
        var_name = f"x_{u}_{v}"
        bqm.add_variable(var_name, data['weight'])
        registry[var_name] = (u, v)
        
    for node in cluster_graph.nodes():
        in_edges = list(cluster_graph.in_edges(node))
        out_edges = list(cluster_graph.out_edges(node))
        
        in_vars = [f"x_{u}_{v}" for u, v in in_edges]
        if len(in_vars) == 0:
            dummy_in = f"dummy_in_{node}"
            bqm.add_variable(dummy_in, AIRCRAFT_ACTIVATION_COST)  
            in_vars.append(dummy_in)
            
        bqm.add_linear_equality_constraint(
            [(var, 1.0) for var in in_vars], constant=-1.0, lagrange_multiplier=P
        )
        
        out_vars = [f"x_{u}_{v}" for u, v in out_edges]
        if len(out_vars) == 0:
            dummy_out = f"dummy_out_{node}"
            bqm.add_variable(dummy_out, AIRCRAFT_ACTIVATION_COST)
            out_vars.append(dummy_out)
            
        bqm.add_linear_equality_constraint(
            [(var, 1.0) for var in out_vars], constant=-1.0, lagrange_multiplier=P
        )
        
    return bqm, P, registry

def solve_bqm(bqm: dimod.BinaryQuadraticModel, registry: dict, num_reads=100):
    """ Solves the BQM using a Composite Approach. """
    sa_sampler = neal.SimulatedAnnealingSampler()
    sa_sampleset = sa_sampler.sample(bqm, num_reads=num_reads)
    
    greedy_sampler = greedy.SteepestDescentSampler()
    final_sampleset = greedy_sampler.sample(bqm, initial_states=sa_sampleset)
    
    best_sample = final_sampleset.first.sample
    energy = final_sampleset.first.energy
    
    selected_edges = []
    for var, value in best_sample.items():
        if value == 1.0 and var in registry:
            selected_edges.append(registry[var])
            
    return selected_edges, energy