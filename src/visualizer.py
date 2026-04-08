# src/visualizer.py
import os
import networkx as nx
import pickle
from pyvis.network import Network
import config

def visualize_subgraph(graph_path: str, focus_airport: str = "DEL", max_nodes: int = 150):
    print(f"Loading graph from {graph_path}...")
    with open(graph_path, 'rb') as f:
        G = pickle.load(f)
        
    print(f"Full graph loaded: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges.")
    
    # Create a subgraph focusing only on flights arriving or departing from the focus_airport
    print(f"Extracting subgraph for airport: {focus_airport}...")
    subgraph_nodes = [
        node for node, data in G.nodes(data=True) 
        if data.get('origin') == focus_airport or data.get('destination') == focus_airport
    ]
    
    # Limit nodes to prevent the visualization from lagging in the browser
    subgraph_nodes = subgraph_nodes[:max_nodes]
    sub_G = G.subgraph(subgraph_nodes)
    
    print(f"Visualizing {sub_G.number_of_nodes()} nodes and {sub_G.number_of_edges()} edges.")
    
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
    print(f"Interactive visualization saved to: {output_html}")
    print("Open this HTML file in Chrome/Edge to view and interact with the graph!")

if __name__ == "__main__":
    graph_file = os.path.join(config.OUTPUT_DIR, "flight_network.gpickle")
    if os.path.exists(graph_file):
        visualize_subgraph(graph_file, focus_airport="DEL", max_nodes=100)
    else:
        print("Graph file not found. Please run main.py first.")