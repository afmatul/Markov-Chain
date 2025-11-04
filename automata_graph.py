# automata_graph.py
import networkx as nx
import matplotlib.pyplot as plt

def draw_automaton(states, P):
    G = nx.DiGraph()
    for i, s in enumerate(states):
        G.add_node(s)
        for j, prob in enumerate(P[i]):
            if prob > 0:
                G.add_edge(states[i], states[j], weight=prob)

    pos = nx.circular_layout(G)
    plt.figure(figsize=(5, 5))
    nx.draw(G, pos,
            with_labels=True,
            node_color="#e3f2fd",
            edgecolors="#1565c0",
            node_size=1500,
            font_size=10,
            font_weight="bold")
    nx.draw_networkx_edge_labels(G, pos,
        edge_labels={(u, v): f"{d['weight']:.2f}" for u, v, d in G.edges(data=True)},
        font_color="#1a237e", font_size=9)
    plt.title("Autómata Probabilístico (Cadenas de Markov)")
    plt.tight_layout()
    plt.show()
