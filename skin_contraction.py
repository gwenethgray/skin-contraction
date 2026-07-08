import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from scipy.spatial.distance import cdist

rng = np.random.default_rng(seed=25)


# PHYSICS

# sample the remaining lifetimes of N cells following lethal radiation hits using a gamma distribution
k_gamma = 2.0 # >1 shape parameter creates a delay
theta = 24.0 / k_gamma # k*theta ~= 24 hours, mean cell cycle duration
def sample_lifetimes(N: int):
	return rng.gamma(shape=k_gamma, scale=theta, size=N)

# calculate surviving fraction of cells by the L-Q model with oxygen enhancement
alpha_default = 0.25 # 0.15 to 0.35 Gy^-1
beta_default = 0.035 # 0.03 to 0.06 Gy^-2
def surviving_fraction(dose_hypoxic: float, alpha: float = alpha_default, beta: float = beta_default, OER: float = 1.0):
	dose_oxic = dose_hypoxic * OER
	return np.exp(-dose_oxic*(alpha + beta*dose_oxic))

# calculate OER from pO2 using Alper-Howard-Flanders equation
# typically ranges between 2.5 and 3.0 for X-rays; use 1.0 instead for high-LET particles
def calculate_OER(pO2: float, max_OER: float = 3.0, half_max_pO2: float = 5.0):
	# m = max_OER; typical value ~3.0
	# K = half_max_pO2; typical range 3 to 5 mmHg
	return (max_OER * pO2 + half_max_pO2) / (pO2 + half_max_pO2)

# increase stiffness of a single irradiated cell
stiffening_rate_min_dying = 1.5 / 48.0 # hr^-1
stiffening_rate_max_dying = 2.5 / 48.0 # hr^-1
stiffening_rate_min_surviving = 0.01 # hr^-1
stiffening_rate_max_surviving = 0.01 # hr^-1
def stiffen_cell(stiffness: float, dt: float, is_dying: bool):
	# dt must be in hours
	stiffening_rate = rng.uniform(stiffening_rate_min_dying, stiffening_rate_max_dying) if is_dying else rng.uniform(stiffening_rate_min_surviving, stiffening_rate_max_surviving)
	return stiffness + stiffening_rate * dt

# increase radius of a single irradiated cell
def expand_cell(radius: float, dt: float, is_dying: bool):
	# dt must be in hours
	hypertrophy_rate = 0.08 if is_dying else 0.02
	return radius + hypertrophy_rate * dt


# INITIALIZE LATTICE

lattice_rows, lattice_cols = 20, 20 # dimensions of hexagonal lattice
N_cells = lattice_rows * lattice_cols # size of epithelial sheet

Rmin, Rmax = 5.0, 7.0 # initial radii for epithelial cells (µm)
d_avg = Rmin + Rmax # mean cell diameter
kmin, kmax = 1.0, 4.0 # initial epithelial cell stiffness (nN/µm)

G = nx.hexagonal_lattice_graph(lattice_rows, lattice_cols, periodic=False)
for node in G.nodes():
	G.nodes[node]['radius'] = rng.uniform(Rmin, Rmax)
	G.nodes[node]['stiffness'] = rng.uniform(kmin, kmax)
	G.nodes[node]['is_dying'] = False
	G.nodes[node]['death_time'] = np.inf

# calculate effective spring constant between two connected cells
def calculate_k_eff(k1: float, k2: float):
	return 1.0 / (1.0 / k1 + 1.0 / k2)

for u, v in G.edges():
	k1 = G.nodes[u]['stiffness']
	k2 = G.nodes[v]['stiffness']
	k_eff_uv = calculate_k_eff(k1, k2)

	R1 = G.nodes[u]['radius']
	R2 = G.nodes[v]['radius']
	r_eq = R1 + R2 # equilibrium distance is sum of radii pre-irradiation

	G[u][v]['k_eff'] = k_eff_uv
	G[u][v]['r_eq'] = r_eq 
	G[u][v]['layout_weight'] = k_eff_uv / r_eq

pos_spring = nx.spring_layout(G, weight='layout_weight', k=d_avg, iterations=200)

# shift and normalize coordinates to fit inside the [-1,1] bounding box imposed by spring layout
all_coords = np.array(list(pos_spring.values()))
min_coord = all_coords.min(axis=0)
max_coord = all_coords.max(axis=0)
for node in pos_spring:
	normalized = (pos_spring[node] - min_coord) / (max_coord - min_coord) # scales to [0,1]
	pos_spring[node] = normalized * 2.0 - 1.0

edge_weights = [G[u][v]['k_eff'] for u, v in G.edges()]

# data arrays
node_sizes = [G.nodes[node]['radius'] * 90 for node in G.nodes()]
node_stiffness = [G.nodes[node]['stiffness'] for node in G.nodes()]
edge_stiffness = [G[u][v]['k_eff'] for u, v in G.edges()]



# SIMULATION

sim_time = 48.0 # hours
nsteps = 48

def simulate(graph, pos, dose, pO2=0.0, sim_time=sim_time, nsteps=nsteps):
	if nsteps <= 0: return graph, pos, []
	dt = sim_time / nsteps
	OER = calculate_OER(pO2)
	S = surviving_fraction(dose, OER=OER)

	cells = list(graph.nodes())
	N_dying = int((1.0 - S) * len(cells))
	
	dying_cell_indices = rng.choice(len(cells), size=N_dying, replace=False)
	dying_cells = [cells[idx] for idx in dying_cell_indices]
	lifetimes = sample_lifetimes(N_dying)

	for node, life in zip(dying_cells, lifetimes):
		graph.nodes[node]['is_dying'] = True
		graph.nodes[node]['death_time'] = life


	coords = np.array([pos[n] for n in cells])
	distance_matrix = cdist(coords, coords)
	history_lateral_extent = [np.histogram(distance_matrix)]

	for i in range(nsteps):
		cur_time = i*dt

		# check for cell deaths
		dead_nodes = [n for n, attr in graph.nodes(data=True) if cur_time >= attr['death_time']]
		if dead_nodes:
			graph.remove_nodes_from(dead_nodes)
			pos = {n: p for n, p in pos.items() if n in graph}

		# update living cell mechanical params
		for node in graph.nodes():
			is_dying = graph.nodes[node]['is_dying']
			R = graph.nodes[node]['radius']
			k = graph.nodes[node]['stiffness']
			graph.nodes[node]['radius'] = expand_cell(R, dt, is_dying)
			graph.nodes[node]['stiffness'] = stiffen_cell(k, dt, is_dying)

		# recalculate positions
		for u, v in graph.edges():
			r_sum = graph.nodes[u]['radius'] + graph.nodes[v]['radius']
			k_eff = calculate_k_eff(graph.nodes[u]['stiffness'], graph.nodes[v]['stiffness'])
			graph[u][v]['k_eff'] = k_eff
			graph[u][v]['layout_weight'] = k_eff / r_sum

		if len(graph.nodes()) > 0:
			pos = nx.spring_layout(graph, pos=pos, weight='layout_weight', k=12.0, iterations=10)

		# recalculate adjacency matrix
		if len(graph.nodes()) > 1:
			remaining_cells = list(graph.nodes())
			coords = np.array([pos[n] for n in remaining_cells])
			distance_matrix = cdist(coords, coords)
			history_lateral_extent.append(np.histogram(distance_matrix))

			for i in range(len(remaining_cells)):
				for j in range(i + 1, len(remaining_cells)):
					u, v = remaining_cells[i], remaining_cells[j]
					allowed_gap = 1.1 * (graph.nodes[u]['radius'] + graph.nodes[v]['radius']) # 10% buffer distance
					scaled_distance = distance_matrix[i, j] * 12.0 # layout coordinates

					if scaled_distance <= allowed_gap:
						if not graph.has_edge(u, v):
							graph.add_edge(u, v)
							r_sum = graph.nodes[u]['radius'] + graph.nodes[v]['radius']
							k_eff = calculate_k_eff(graph.nodes[u]['stiffness'], graph.nodes[v]['stiffness'])
							graph[u][v]['k_eff'] = k_eff
							graph[u][v]['layout_weight'] = k_eff / r_sum

	return graph, pos, history_lateral_extent


dose = 4.0 # Gy

G, pos_spring, history_lateral_extent = simulate(G, pos_spring, dose, sim_time=0.0, nsteps=0)

edge_weights = [G[u][v]['k_eff'] for u, v in G.edges()]
node_sizes = [G.nodes[node]['radius'] * 90 for node in G.nodes()]
node_stiffness = [G.nodes[node]['stiffness'] for node in G.nodes()]
edge_stiffness = [G[u][v]['k_eff'] for u, v in G.edges()]

plt.figure(figsize=(8,6))

sc = nx.draw_networkx_nodes(
	G, pos_spring,
	node_size=node_sizes,
	node_color=node_stiffness,
	edgecolors='black',
	cmap=plt.cm.plasma,
	alpha=0.8
)

eg = nx.draw_networkx_edges(
	G, pos_spring,
	width=edge_stiffness,
	edge_color=edge_stiffness,
	edge_cmap=plt.cm.viridis,
	alpha=0.8
)

cbar = plt.colorbar(sc, pad=0.02)
cbar.set_label('Cell Stiffness $k$ (nN/$\mu$m)', rotation=270, labelpad=15)

plt.title('Epithelial Cell Lattice')
plt.axis('off')
plt.tight_layout()
plt.show()