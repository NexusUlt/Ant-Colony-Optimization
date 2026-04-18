import streamlit as st
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import random
import time

# ==========================================
# 1. 初期設定と舞台の構築
# ==========================================
st.set_page_config(page_title="Biological Network Optimization", layout="wide")
st.title("群知能ネットワーク最適化（Biological Traversal）")
st.markdown("微生物や粘菌のネットワーク形成プロセスを模倣し、フェロモンの蓄積と揮発による「自己組織化」をリアルタイムに観測します。")

# グラフ構造のキャッシュ（再計算の防止）
@st.cache_resource
def build_base_graph():
    G = nx.hexagonal_lattice_graph(5, 5)
    pos = nx.get_node_attributes(G, 'pos')
    
    # 座標の正規化
    center_node = min(pos.keys(), key=lambda k: (pos[k][0]-2.0)**2 + (pos[k][1]-4.3)**2)
    
    # デフォルトのターゲットを3箇所配置
    potential_targets = sorted(pos.keys(), key=lambda k: -((pos[k][0]-pos[center_node][0])**2 + (pos[k][1]-pos[center_node][1])**2))
    default_targets = [potential_targets[0], potential_targets[5], potential_targets[15]]
    
    return G, pos, center_node, default_targets

G_base, pos, start_node, default_targets = build_base_graph()

# ==========================================
# 2. 動的状態（State）の管理
# ==========================================
if 'pheromones' not in st.session_state:
    st.session_state.pheromones = {edge: 1.0 for edge in G_base.edges()}
if 'obstacles' not in st.session_state:
    st.session_state.obstacles = set()
if 'targets' not in st.session_state:
    st.session_state.targets = set(default_targets)
if 'epoch' not in st.session_state:
    st.session_state.epoch = 0
if 'is_running' not in st.session_state:
    st.session_state.is_running = False

# ==========================================
# 3. UIコンポーネント（介入と操作）
# ==========================================
col_ctrl, col_plot = st.columns([1, 2.5])

with col_ctrl:
    st.header("環境パラメータ")
    agents_per_epoch = st.slider("1世代のエージェント数", 10, 200, 50, step=10)
    decay_rate = st.slider("フェロモン揮発率 (ρ)", 0.01, 0.50, 0.10, step=0.01)
    alpha = st.slider("フェロモン依存度 (α)", 0.0, 5.0, 2.0, step=0.1)
    
    st.markdown("---")
    st.header("環境への介入")
    if st.button("☣️ 毒（障害物）をランダム投下"):
        available_nodes = list(set(G_base.nodes()) - st.session_state.obstacles - st.session_state.targets - {start_node})
        if available_nodes:
            new_obstacles = random.sample(available_nodes, min(5, len(available_nodes)))
            st.session_state.obstacles.update(new_obstacles)
    
    if st.button("🎯 新たなターゲット（餌）を配置"):
        available_nodes = list(set(G_base.nodes()) - st.session_state.obstacles - st.session_state.targets - {start_node})
        if available_nodes:
            st.session_state.targets.add(random.choice(available_nodes))
            
    if st.button("🔄 環境のリセット"):
        st.session_state.pheromones = {edge: 1.0 for edge in G_base.edges()}
        st.session_state.obstacles = set()
        st.session_state.targets = set(default_targets)
        st.session_state.epoch = 0
        st.session_state.is_running = False

    st.markdown("---")
    # シミュレーションの実行制御
    run_button = st.button("▶️ シミュレーション開始 / 停止")
    if run_button:
        st.session_state.is_running = not st.session_state.is_running

# ==========================================
# 4. 最適化アルゴリズム（Ant Colony Optimization）
# ==========================================
def run_simulation_epoch():
    G = G_base.copy()
    G.remove_nodes_from(st.session_state.obstacles)
    
    if not st.session_state.targets or start_node not in G:
        return
        
    # 揮発プロセス
    for edge in st.session_state.pheromones:
        st.session_state.pheromones[edge] = max(0.1, st.session_state.pheromones[edge] * (1.0 - decay_rate))
        
    # エージェントの探索プロセス
    successful_paths = []
    
    for _ in range(agents_per_epoch):
        current = start_node
        path = [current]
        visited = {current}
        
        for _ in range(30): # 最大探索ステップ
            if current in st.session_state.targets:
                successful_paths.append(path)
                break
                
            neighbors = list(G.neighbors(current))
            unvisited = [n for n in neighbors if n not in visited]
            
            if not unvisited:
                break # 行き止まり
                
            # 確率的選択の計算（数理モデルの適用）
            weights = []
            for n in unvisited:
                edge = (current, n) if (current, n) in st.session_state.pheromones else (n, current)
                tau = st.session_state.pheromones.get(edge, 1.0)
                # 発見的情報（最寄りのターゲットまでの直線距離の逆数）
                min_dist = min([np.sqrt((pos[n][0]-pos[t][0])**2 + (pos[n][1]-pos[t][1])**2) for t in st.session_state.targets])
                eta = 1.0 / (min_dist + 0.001)
                
                weight = (tau ** alpha) * (eta ** 2.0)
                weights.append(weight)
                
            if sum(weights) == 0:
                next_node = random.choice(unvisited)
            else:
                next_node = random.choices(unvisited, weights=weights, k=1)[0]
                
            path.append(next_node)
            visited.add(next_node)
            current = next_node
            
    # フェロモンの蓄積（成功報酬）
    for path in successful_paths:
        reward = 10.0 / len(path) # 短い経路ほど強い報酬
        for u, v in zip(path[:-1], path[1:]):
            edge = (u, v) if (u, v) in st.session_state.pheromones else (v, u)
            st.session_state.pheromones[edge] += reward

# ==========================================
# 5. 剥き出しのLIVE感（描画プロセス）
# ==========================================
with col_plot:
    plot_placeholder = st.empty()
    st.markdown(f"**現在の世代（Epoch）:** {st.session_state.epoch}")
    
    def draw_network():
        fig, ax = plt.subplots(figsize=(10, 10), facecolor='white')
        ax.set_aspect('equal')
        ax.axis('off')
        
        # エッジの描画（フェロモン濃度による太さと色の変化）
        edges = G_base.edges()
        weights = [st.session_state.pheromones.get(e, 0.1) for e in edges]
        max_weight = max(weights) if weights else 1.0
        normalized_weights = [min(w / max_weight, 1.0) for w in weights]
        
        edge_colors = [plt.cm.viridis(w) for w in normalized_weights]
        edge_widths = [0.5 + (w * 8.0) for w in normalized_weights]
        
        nx.draw_networkx_edges(G_base, pos, ax=ax, edgelist=edges, edge_color=edge_colors, width=edge_widths, alpha=0.7)
        
        # ノードの描画（役割による差別化）
        normal_nodes = list(set(G_base.nodes()) - {start_node} - st.session_state.targets - st.session_state.obstacles)
        nx.draw_networkx_nodes(G_base, pos, nodelist=normal_nodes, ax=ax, node_size=10, node_color="#DDDDDD")
        nx.draw_networkx_nodes(G_base, pos, nodelist=list(st.session_state.obstacles), ax=ax, node_size=150, node_color="black", label="Toxin (Obstacle)")
        nx.draw_networkx_nodes(G_base, pos, nodelist=list(st.session_state.targets), ax=ax, node_size=200, node_color="#00A2FF", label="Target (Food)")
        nx.draw_networkx_nodes(G_base, pos, nodelist=[start_node], ax=ax, node_size=250, node_color="#FF3366", label="Start (Nest)")
        
        ax.legend(loc="upper left", frameon=False)
        plot_placeholder.pyplot(fig)
        plt.close(fig)

    draw_network()

# ==========================================
# 6. アニメーション・ループ
# ==========================================
if st.session_state.is_running:
    run_simulation_epoch()
    st.session_state.epoch += 1
    time.sleep(0.05) # 描画負荷の軽減
    st.rerun()