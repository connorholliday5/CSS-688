import os, argparse, math, random, colorsys
from collections import defaultdict, deque

import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from networkx.algorithms.community import greedy_modularity_communities

def load_edge_list(path: str, sep: str = "|"):
    if not os.path.exists(path):
        raise FileNotFoundError(f"CSV not found: {path}")
    df = pd.read_csv(path, sep=sep, engine="python", on_bad_lines="skip")
    if df.shape[1] < 2:
        raise ValueError("CSV must have at least two columns for edges.")
    df = df.rename(columns={df.columns[0]: "person_a", df.columns[1]: "person_b"})
    df["person_a"] = df["person_a"].astype(str).str.strip()
    df["person_b"] = df["person_b"].astype(str).str.strip()
    df = df.replace({"": pd.NA}).dropna(subset=["person_a", "person_b"])
    edges = list(df[["person_a", "person_b"]].itertuples(index=False, name=None))
    if not edges:
        raise ValueError("No valid edges found after parsing.")
    return edges

def build_undirected_adj(edges):
    adj = defaultdict(set)
    for u, v in edges:
        if u == v: continue
        adj[u].add(v); adj[v].add(u)
    return adj

def bfs_connected_sample(adj, seed=None, limit=250, rng=None):
    if not adj: return set()
    start = seed if seed in adj else (rng.choice(list(adj)) if rng else max(adj, key=lambda n: len(adj[n])))
    q, vis = deque([start]), {start}
    while q and len(vis) < limit:
        u = q.popleft()
        for v in adj[u]:
            if v not in vis:
                vis.add(v); q.append(v)
                if len(vis) >= limit: break
    return vis

def nx_graph_from_adj(adj):
    G = nx.Graph()
    for u in adj:
        for v in adj[u]:
            if not G.has_edge(u, v):
                G.add_edge(u, v)
    return G


def dijkstra_shortest_path(adj, start, goal):
    import heapq
    if start not in adj or goal not in adj: return None, math.inf
    dist, prev, pq, seen = {start:0}, {}, [(0,start)], set()
    while pq:
        d,u = heapq.heappop(pq)
        if u in seen: continue
        if u == goal: break
        seen.add(u)
        for v in adj[u]:
            nd = d + 1
            if nd < dist.get(v, float("inf")):
                dist[v] = nd; prev[v] = u; heapq.heappush(pq,(nd,v))
    if goal not in dist: return None, math.inf
    path = [goal]
    while path[-1] != start: path.append(prev[path[-1]])
    path.reverse()
    return path, dist[goal]

def astar_shortest_path(adj, start, goal, h=lambda _: 0):
    import heapq
    if start not in adj or goal not in adj: return None, math.inf
    g, f, prev, pq, closed = {start:0}, {start:h(start)}, {}, [(h(start), start)], set()
    while pq:
        _, u = heapq.heappop(pq)
        if u in closed: continue
        if u == goal:
            path = [u]
            while path[-1] != start: path.append(prev[path[-1]])
            path.reverse(); return path, g[u]
        closed.add(u)
        for v in adj[u]:
            tg = g[u] + 1
            if tg < g.get(v, float("inf")):
                prev[v] = u; g[v] = tg; f[v] = tg + h(v)
                heapq.heappush(pq, (f[v], v))
    return None, math.inf


def prim_mst(adj):
    import heapq
    if not adj: return set()
    start = next(iter(adj)); vis = {start}
    edges = [(1, start, v) for v in adj[start]]; heapq.heapify(edges)
    mst = set()
    while edges:
        _, u, v = heapq.heappop(edges)
        if v in vis: continue
        vis.add(v); mst.add(frozenset((u,v)))
        for x in adj[v]:
            if x not in vis: heapq.heappush(edges,(1,v,x))
    return mst

def kruskal_mst(adj):
    edges, seen = [], set()
    for u in adj:
        for v in adj[u]:
            a,b = (u,v) if u<=v else (v,u)
            if (a,b) not in seen: seen.add((a,b)); edges.append((1,a,b))
    parent, rank = {}, {}
    def find(x):
        parent.setdefault(x,x); rank.setdefault(x,0)
        if parent[x]!=x: parent[x]=find(parent[x])
        return parent[x]
    def union(a,b):
        ra,rb = find(a),find(b)
        if ra==rb: return False
        if rank[ra]<rank[rb]: parent[ra]=rb
        elif rank[ra]>rank[rb]: parent[rb]=ra
        else: parent[rb]=ra; rank[ra]+=1
        return True
    mst=set()
    for _,u,v in sorted(edges):
        if union(u,v): mst.add(frozenset((u,v)))
    return mst

def compute_hits_numpy(G, max_iter=200, tol=1e-8):
    nodes = list(G)
    if not nodes: return {}, {}
    A = nx.to_numpy_array(G, nodelist=nodes, dtype=float)
    h = np.ones(len(nodes)); a = np.ones(len(nodes))
    for _ in range(max_iter):
        a_new = A.T @ h; h_new = A @ a_new
        a_new /= (np.linalg.norm(a_new) or 1.0)
        h_new /= (np.linalg.norm(h_new) or 1.0)
        if np.linalg.norm(a-a_new,1) < tol and np.linalg.norm(h-h_new,1) < tol:
            a,h = a_new,h_new; break
        a,h = a_new,h_new
    return ({nodes[i]:float(h[i]) for i in range(len(nodes))},
            {nodes[i]:float(a[i]) for i in range(len(nodes))})


def detect_communities(G):
    if G.number_of_nodes()==0: return {}
    comms = list(greedy_modularity_communities(G))
    node2c = {}
    for cid, cset in enumerate(comms):
        for n in cset: node2c[n]=cid
    for n in G: node2c.setdefault(n, len(comms))  # leftover bin
    return node2c

def _norm(scores):
    vals = list(scores.values())
    mn, mx = min(vals), max(vals)
    return {n:(0.5 if mx==mn else (scores[n]-mn)/(mx-mn)) for n in scores}

def _sizes(s, lo=120, hi=2200):
    return {n: lo + (hi-lo)*s[n] for n in s}

def _colors(node2c, s, n_comms):
    hues = [(i/max(1,n_comms)) for i in range(n_comms or 1)]
    sat = 0.55
    out={}
    for n in s:
        hue = hues[node2c.get(n,0)%len(hues)]
        v = max(0.35, 1.0 - 0.65*s[n])  # darker for higher rank
        out[n] = colorsys.hsv_to_rgb(hue, sat, v)
    return out

def visualize_rank(G, scores, title, outpath_png, pos=None, top_labels=10):
    if G.number_of_nodes()==0: return pos
    node2c = detect_communities(G)
    s = _norm(scores)
    sizes = _sizes(s)
    colors = _colors(node2c, s, len(set(node2c.values())))
    if pos is None:
        k = 1 / math.sqrt(max(1, G.number_of_nodes())) * 3.0
        pos = nx.spring_layout(G, seed=42, k=k, iterations=200)
    intra = [(u,v) for u,v in G.edges() if node2c.get(u)==node2c.get(v)]
    inter = [(u,v) for u,v in G.edges() if node2c.get(u)!=node2c.get(v)]

    plt.figure(figsize=(11,8.5))
    ax = plt.gca()
    if inter: nx.draw_networkx_edges(G, pos, edgelist=inter, alpha=0.08, width=0.6, ax=ax)
    if intra: nx.draw_networkx_edges(G, pos, edgelist=intra, alpha=0.18, width=1.0, ax=ax)
    nx.draw_networkx_nodes(
        G, pos,
        node_size=[sizes[n] for n in G.nodes()],
        node_color=[colors[n] for n in G.nodes()],
        linewidths=0.6, edgecolors=(0.95,0.95,0.95), ax=ax
    )
    # label a few top nodes
    top = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_labels]
    labels = {n:str(n) for n,_ in top}
    nx.draw_networkx_labels(G, pos, labels=labels, font_size=8, font_weight="bold")
    ax.set_title(title); ax.set_axis_off(); plt.tight_layout(); plt.savefig(outpath_png, dpi=220); plt.close()
    return pos

def visualize_mst(G_mst, outpath_png):
    plt.figure(figsize=(10,8))
    pos = nx.spring_layout(G_mst, seed=42)
    nx.draw_networkx_edges(G_mst, pos, alpha=0.25)
    nx.draw_networkx_nodes(G_mst, pos, node_size=80)
    plt.title("Minimum Spanning Tree (MST-only)")
    plt.axis("off"); plt.tight_layout(); plt.savefig(outpath_png, dpi=220); plt.close()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="person_knows_person.csv", help="edge CSV (first two cols)")
    p.add_argument("--sep", default="|", help="CSV delimiter (default: |)")
    p.add_argument("--max_nodes", type=int, default=250, help="if graph is larger, sample a connected subgraph")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--start", type=str, default=None)
    p.add_argument("--goal", type=str, default=None)
    args = p.parse_args()
    rng = random.Random(args.seed)

    # 1) Load & (optional) sample
    edges = load_edge_list(args.input, sep=args.sep)
    adj_full = build_undirected_adj(edges)
    if len(adj_full) == 0:
        print("Empty graph."); return
    if len(adj_full) > args.max_nodes:
        sub = bfs_connected_sample(adj_full, seed=args.start, limit=args.max_nodes, rng=rng)
        edges_small = [(u,v) for (u,v) in edges if u in sub and v in sub]
        small_csv = os.path.join( "person_knows_person_small.csv")
        pd.DataFrame(edges_small, columns=["person_a","person_b"]).to_csv(small_csv, index=False, sep=args.sep)
        print(f"Sampled subgraph -> {small_csv} ({len(sub)} nodes, {len(edges_small)} edges)")
        adj = build_undirected_adj(edges_small)
    else:
        adj = adj_full

    # 2) Shortest path (Dijkstra & A*)
    nodes = list(adj.keys())
    start = args.start if args.start in adj else rng.choice(nodes)
    goal = args.goal if args.goal in adj and args.goal != start else rng.choice([n for n in nodes if n != start])
    d_path, d_len = dijkstra_shortest_path(adj, start, goal)
    a_path, a_len = astar_shortest_path(adj, start, goal, h=lambda _: 0)

    print("Shortest path demo:")
    if d_path is None:
        print("  No path between start and goal.")
    else:
        print(f"  Start={start} Goal={goal} | Dijkstra hops={d_len} A* hops={a_len} | Same path? {d_path==a_path}")
        print("  Path:", " -> ".join(map(str, d_path)))

    # 3) MST (Prim & Kruskal) + remove other edges
    mst_p = prim_mst(adj)
    mst_k = kruskal_mst(adj)
    print(f"MST edges: Prim={len(mst_p)}, Kruskal={len(mst_k)}, Identical? {mst_p==mst_k}")

    # “remove other edges”: write MST-only CSV and render MST PNG
    mst_edges = sorted(list({tuple(sorted(list(e))) for e in mst_k}))
    mst_csv = os.path.join( "graph_mst_edges.csv")
    pd.DataFrame(mst_edges, columns=["person_a","person_b"]).to_csv(mst_csv, index=False, sep=args.sep)
    G_mst = nx.Graph(); G_mst.add_edges_from(mst_edges)
    visualize_mst(G_mst, os.path.join( "mst_visual.png"))

    # 4) PageRank & HITS + visualizations (PNG only)
    G = nx_graph_from_adj(adj)
    pagerank_scores = nx.pagerank(G, alpha=0.85)
    hits_hubs, hits_auth = compute_hits_numpy(G)

    pos = None
    pr_png   = os.path.join( "pagerank_visual.png")
    pos = visualize_rank(G, pagerank_scores,
                         "PageRank — size & darkness = importance; hue = community",
                         pr_png, pos=pos)
    hitsA_png = os.path.join( "hits_authority_visual.png")
    pos = visualize_rank(G, hits_auth,
                         "HITS Authority — size & darkness = authority; hue = community",
                         hitsA_png, pos=pos)
    hitsH_png = os.path.join( "hits_hub_visual.png")
    visualize_rank(G, hits_hubs,
                   "HITS Hub — size & darkness = hubness; hue = community",
                   hitsH_png, pos=pos)

    # 5) Brief report
    report = os.path.join( "graph_hw_report.txt")
    with open(report, "w") as f:
        f.write("Graph HW Report\n")
        f.write(f"Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}\n")
        f.write(f"Start: {start}  Goal: {goal}\n")
        if d_path is None:
            f.write("No path found between start and goal.\n")
        else:
            f.write(f"Dijkstra hops: {d_len}\nA* hops: {a_len}\nPaths equal? {d_path==a_path}\n")
            f.write("Path: " + " -> ".join(map(str, d_path)) + "\n")
        f.write(f"\nMST (Kruskal) edges: {len(mst_k)} | Prim edges: {len(mst_p)} | Identical? {mst_p==mst_k}\n")
        f.write("Outputs:\n")
        f.write(f"  MST edges CSV: {mst_csv}\n")
        f.write(f"  PNGs: {pr_png}, {hitsA_png}, {hitsH_png}, {os.path.join('mst_visual.png')}\n")
    print("Done. PNGs and report written to:")

if __name__ == "__main__":
    main()
