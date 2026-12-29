"""
ServiceScope step 3 - part-contact graph.

Two parts are "in contact" when the gap between their meshes is <= tol (mm),
or when they overlap (typical for a screw shank inside a hole).
Method: bounding-box pre-filter, then an exact mesh distance check with FCL.

Run from the servicescope folder:
  python -m core.contacts assemblies/output/appliance_revA.step \
         --bom assemblies/output/bom_revA.csv --json assemblies/output/contacts_revA.json
Optional picture:  add  --plot assemblies/output/graph_revA.png   (needs: pip install matplotlib)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import networkx as nx

from core.collide import Body
from core.loader import load_assembly


def _boxes_close(a, b, tol):
    """True if the two axis-aligned boxes are within tol of each other."""
    return bool(np.all(a[0] - tol <= b[1]) and np.all(b[0] - tol <= a[1]))


def build_contact_graph(parts, tol=0.1):
    """Return a networkx Graph. Nodes = part names, edges = contacts."""
    bodies = {p.name: Body(p.mesh) for p in parts}
    G = nx.Graph()
    for p in parts:
        G.add_node(p.name, category=p.category, bom_line=p.bom_line,
                   centroid=[round(float(x), 2) for x in p.mesh.bounds.mean(axis=0)])

    n = len(parts)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = parts[i], parts[j]
            if not _boxes_close(a.bounds, b.bounds, tol):
                continue
            overlap = bodies[a.name].hits(bodies[b.name])
            dist = 0.0 if overlap else bodies[a.name].distance(bodies[b.name])
            if overlap or dist <= tol:
                lo = np.maximum(a.bounds[0], b.bounds[0])
                hi = np.minimum(a.bounds[1], b.bounds[1])
                center = ((lo + hi) / 2).round(2).tolist()
                G.add_edge(a.name, b.name, distance=round(max(dist, 0.0), 4),
                           overlap=overlap, center=center)

    # A fastener "fastens" the non-fastener parts it touches.
    for name, data in G.nodes(data=True):
        if data["category"] == "fastener":
            data["fastens"] = sorted(
                nb for nb in G.neighbors(name) if G.nodes[nb]["category"] != "fastener"
            )
    return G


def graph_to_dict(G, tol):
    return {
        "tolerance_mm": tol,
        "nodes": [dict(id=n, **d) for n, d in G.nodes(data=True)],
        "edges": [dict(a=u, b=v, **d) for u, v, d in G.edges(data=True)],
    }


def plot_graph(G, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed - skipping plot (pip install matplotlib)")
        return
    colors = {"structure": "#4c78a8", "component": "#59a14f", "fastener": "#e15759",
              "other": "#b6992d", "unknown": "#999999"}
    pos = nx.spring_layout(G, seed=3, k=0.6)
    fig, ax = plt.subplots(figsize=(13, 9))
    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.4)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=350,
                           node_color=[colors.get(G.nodes[n]["category"], "#999999")
                                       for n in G])
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=6)
    ax.set_title("Part-contact graph  (blue structure, green component, "
                 "red fastener, yellow other)")
    ax.axis("off")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Graph picture written to {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build the part-contact graph")
    ap.add_argument("step")
    ap.add_argument("--bom", default=None)
    ap.add_argument("--tol", type=float, default=0.1, help="contact gap tolerance, mm")
    ap.add_argument("--json", default=None, help="write graph json here")
    ap.add_argument("--plot", default=None, help="write graph png here")
    args = ap.parse_args()

    parts, report = load_assembly(args.step, args.bom)
    print(f"Loaded {report['parts']} parts. Checking contacts (tol = {args.tol} mm)...")
    G = build_contact_graph(parts, tol=args.tol)

    print(f"\nContacts found: {G.number_of_edges()} between {G.number_of_nodes()} parts")
    isolated = [n for n in G if G.degree(n) == 0]
    print("Parts with NO contact:", isolated if isolated else "none")
    comps = list(nx.connected_components(G))
    print(f"Connected groups: {len(comps)}")

    print("\nNeighbours of each non-fastener part:")
    for n, d in G.nodes(data=True):
        if d["category"] != "fastener":
            print(f"  {n:<16} -> {', '.join(sorted(G.neighbors(n)))}")

    print("\nWhat each fastener holds together:")
    for n, d in G.nodes(data=True):
        if d["category"] == "fastener":
            print(f"  {n:<16} -> {', '.join(d['fastens'])}")

    if args.json:
        Path(args.json).write_text(json.dumps(graph_to_dict(G, args.tol), indent=2),
                                   encoding="utf-8")
        print(f"\nGraph json written to {args.json}")
    if args.plot:
        plot_graph(G, args.plot)
