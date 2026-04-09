# src/visualizer.py
import os
import networkx as nx
import pickle
import matplotlib.pyplot as plt
from pyvis.network import Network
import config
from logger import log

def visualize_subgraph(graph_path: str, focus_airport: str = "DEL", max_nodes: int = 150):
    log.info(f"Loading graph from {graph_path}...")
    with open(graph_path, 'rb') as f:
        G = pickle.load(f)
        
    log.info(f"Full graph loaded: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges.")
    
    # Create a subgraph focusing only on flights arriving or departing from the focus_airport
    log.info(f"Extracting subgraph for airport: {focus_airport}...")
    subgraph_nodes = [
        node for node, data in G.nodes(data=True) 
        if data.get('origin') == focus_airport or data.get('destination') == focus_airport
    ]
    
    # Limit nodes to prevent the visualization from lagging in the browser
    subgraph_nodes = subgraph_nodes[:max_nodes]
    sub_G = G.subgraph(subgraph_nodes)
    
    log.info(f"Visualizing {sub_G.number_of_nodes()} nodes and {sub_G.number_of_edges()} edges.")
    
    # Initialize PyVis network
    net = Network(height="750px", width="100%", bgcolor="#222222", font_color="white", directed=True)
    
    # Customize the physics engine so it looks good (spreads out nicely)
    net.barnes_hut(gravity=-8000, central_gravity=0.3, spring_length=150)

    # Add nodes with hover data
    for node, data in sub_G.nodes(data=True):
        hover_text = (
            f"Flight: {node}\n"
            f"Route: {data.get('origin')} -> {data.get('destination')}\n"
            f"Dep: {data.get('departure')}\n"
            f"Arr: {data.get('arrival')}"
        )
        # Color code based on if it's departing or arriving at our focus airport
        color = "#00BFFF" if data.get('origin') == focus_airport else "#FF4500"
        
        net.add_node(node, label=node, title=hover_text, color=color, size=15)

    # Add edges with hover data showing turnaround time
    for source, target, data in sub_G.edges(data=True):
        tat = data.get('turnaround_mins', 0)
        net.add_edge(source, target, title=f"Turnaround: {tat} mins", width=1.5, color="#555555")

    # Save to HTML
    output_html = os.path.join(config.OUTPUT_DIR, f"{focus_airport}_network_vis.html")
    net.write_html(output_html)
    log.info(f"Interactive visualization saved to: {output_html}")
    log.info("Open this HTML file in Chrome/Edge to view and interact with the graph!")

def plot_single_cluster(cluster_graph: nx.DiGraph, cluster_id: int, window_id: int):
    """
    Plots a highly detailed, presentation-ready visualization of a single QUBO cluster.
    """
    log.info(f"Generating visualization for Window {window_id}, Cluster {cluster_id}...")
    
    plt.figure(figsize=(12, 8))
    
    # Use a spring layout to naturally group connected nodes
    pos = nx.spring_layout(cluster_graph, k=0.5, iterations=50)
    
    # Extract node attributes for styling
    airports = nx.get_node_attributes(cluster_graph, 'origin')
    unique_airports = list(set(airports.values()))
    
    # Draw nodes, coloring them by their origin airport to show geographic mixing
    # Handle matplotlib colormap API updates smoothly
    try:
        color_map = plt.colormaps['tab10'] 
    except AttributeError:
        color_map = plt.cm.get_cmap('tab10')
        
    # Modulo 10 ensures we don't go out of index if there are more than 10 airports
    node_colors = [color_map(unique_airports.index(airports[node]) % 10) for node in cluster_graph.nodes()]
    
    nx.draw_networkx_nodes(
        cluster_graph, pos, 
        node_size=300, 
        node_color=node_colors, 
        alpha=0.9,
        edgecolors='white'
    )
    
    # Draw edges with varying thickness based on weight (turnaround cost)
    edges = cluster_graph.edges(data=True)
    weights = [data['weight'] for u, v, data in edges]
    # Normalize weights for visual thickness (thinner = cheaper/tighter connection)
    max_weight = max(weights) if weights else 1
    edge_widths = [(w / max_weight) * 2 for w in weights]
    
    nx.draw_networkx_edges(
        cluster_graph, pos, 
        width=edge_widths, 
        alpha=0.4, 
        edge_color='gray',
        arrows=True,
        arrowsize=10
    )
    
    # Add minimal labels (just the Flight ID numbers to avoid clutter)
    labels = {node: node.split('_')[1] for node in cluster_graph.nodes()}
    nx.draw_networkx_labels(cluster_graph, pos, labels=labels, font_size=8, font_weight='bold')
    
    # Create a legend for the airports
    import matplotlib.lines as mlines
    legend_handles = [mlines.Line2D([], [], color=color_map(i % 10), marker='o', linestyle='None',
                                    markersize=10, label=airport) 
                      for i, airport in enumerate(unique_airports)]
    plt.legend(handles=legend_handles, title="Origin Airport", loc='upper left')
    
    plt.title(f"Phase 3: Louvain QUBO Cluster Topology\n(Window {window_id} | Cluster {cluster_id} | {cluster_graph.number_of_nodes()} Flights)", fontsize=14)
    plt.axis('off')
    
    # Save the plot
    output_filename = os.path.join(config.OUTPUT_DIR, f"viz_window{window_id}_cluster{cluster_id}.png")
    plt.tight_layout()
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    plt.close()
    
    log.info(f"Saved cluster visualization to {output_filename}")

def generate_visualizations():
    """Loads the decomposed clusters and visualizes a representative sample."""
    clusters_path = os.path.join(config.OUTPUT_DIR, "qubo_clusters.gpickle")
    
    if not os.path.exists(clusters_path):
        log.error("Cluster data not found. Run main.py first.")
        return
        
    log.info(f"Loading clusters from {clusters_path}...")
    with open(clusters_path, 'rb') as f:
        all_clusters = pickle.load(f)
        
    # We don't want to plot all 50+ clusters. Let's pick the largest one from Window 1
    window_1_clusters = [c for c in all_clusters if c['window_id'] == 1]
    if window_1_clusters:
        largest_cluster = max(window_1_clusters, key=lambda c: c['graph'].number_of_nodes())
        plot_single_cluster(largest_cluster['graph'], largest_cluster['cluster_id'], largest_cluster['window_id'])
    else:
        log.warning("No clusters found for Window 1. Check your decomposition outputs.")

if __name__ == "__main__":
    graph_file = os.path.join(config.OUTPUT_DIR, "flight_network.gpickle")
    
    if os.path.exists(graph_file):
        log.info("--- Starting Visualization Generation ---")
        
        # 1. Generate the HTML PyVis Subgraph
        visualize_subgraph(graph_file, focus_airport="DEL", max_nodes=100)
        
        # 2. Generate the static PNG of the QUBO cluster (THIS WAS MISSING BEFORE)
        generate_visualizations()
        
        log.info("--- Visualizations Completed Successfully ---")
    else:
        log.error("Graph file not found. Please run main.py first.")