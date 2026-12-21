import numpy as N
import time
from tracer.object import AssembledObject
from ray_trace_utils.vector_manipulations import AABB
import logging

def _overlaps(minpoints, maxpoints, lo, hi):
	"""
	Boundaries (3 by n boxes) in the node [lo, hi]: overlapping it with a non-zero extent along each
	axis, or flat along an axis and within the node's range there. A boundary touching a split plane
	from one side is in that child only (no duplicate in the other): the traversal visits both
	children of a ray reaching the plane within the node, so that a hit on the plane is still found.
	"""
	flat = minpoints == maxpoints
	return (((maxpoints > lo) & (minpoints < hi)) | (flat & (minpoints >= lo) & (maxpoints <= hi))).all(axis=0)

class Kdtodo(object):
	'''
	A class to keep track of the node traversal. Used by the traversal method of the tree.
	'''
	def __init__(self, node, tmin, tmax):
		self.node = node
		self.tmin = tmin
		self.tmax = tmax

class KdTree(object):
	'''
	Acceleration tree stucture class containing building methods and traversal methods.
	'''
	def __init__(self, assembly, max_depth=N.inf, min_leaf=1, loglevel=logging.DEBUG, debug=False, fast=False, t_trav=1., t_isec=1., empty_bonus=0.2, split_threshold=None):
		self.loglevel = loglevel
		self.nodes = []
		
		# SAH costs: only the ratio t_isec/t_trav matters. Measured with the numpy traversal:
		# 50-90 ns per (node, ray) step, and 50-110 ns per ray tested by a triangle, plate, sphere,
		# cylinder or dish (plus a fixed 35-90 us per surface call, not in the SAH). Hence
		# t_isec = t_trav, which was within 3% of the fastest trace at 200k-400k rays on a
		# mesh, a heliostat field, a sphere bed and a tube bank.
		self.t_trav=t_trav
		self.t_isec=t_isec
		self.empty_bonus=empty_bonus
		self.split_threshold=split_threshold
		self.fast = fast
		self.min_leaf=min_leaf
		self.max_depth=max_depth
		self.traversal_chunk = 1<<18 # rays traversed together (bounds the frontier memory)

		# Get boundaries
		if isinstance(assembly, AssembledObject):
			self.objects = [assembly]
		else:
			self.objects = assembly.get_objects()

		self.n_surfs = len(assembly.get_surfaces())
		self.debug = debug
		self.build_tree()

	def build_tree(self):
		logging.log(self.loglevel, 'Building tree')
		t0 = time.time()
		boundaries = [o.get_boundaries() for o in self.objects]
		bounds_per_object = N.array([len(b) for b in boundaries]) # boundaries per object
		if (bounds_per_object == 0).all():
			raise Exception('No boundary defined in the assembly, please revert to non-accelerated ray-tracing')
		total_bounds = N.sum(bounds_per_object) # total number of boundaries

		surf_per_object = N.array([len(o.get_surfaces()) for o in self.objects]) # number of surfaces per object
		idx_surfs_per_object = [N.arange(N.sum(surf_per_object[:i]), N.sum(surf_per_object[:i+1])) for i, spo in enumerate(surf_per_object)] # Ordered index of the surfaces in each object.
		bound_surfs = [] # bound_surfs[i]: indices of the surfaces enclosed by boundary i

		minpoints = N.empty((3,total_bounds))
		maxpoints = N.empty((3,total_bounds))
		bounds = N.empty((3,2*total_bounds))
		
		always_relevant = [] # This handles situations in which we have no declared boundaries. This attribute gets used by the traversal algorithm to always make the listed objects relevant in the ray-trace.
		i = 0
		# load all the data

		for index, bounds_o in enumerate(boundaries):
			if len(bounds_o) == 0:
				always_relevant.append(idx_surfs_per_object[index])
			else:
				covered = N.zeros(len(idx_surfs_per_object[index]), dtype=bool)
				for b in bounds_o:
					sub = getattr(b, 'surfaces', None) # boundary of a subset of the object's surfaces
					if sub is None:
						covered[:] = True
						bound_surfs.append(idx_surfs_per_object[index])
					else:
						covered[sub] = True
						bound_surfs.append(idx_surfs_per_object[index][sub])
					minpoints[:,i] = b._minpoint
					maxpoints[:,i] = b._maxpoint
					bounds[:,2*i] = b._minpoint
					bounds[:,2*i+1] = b._maxpoint
					i+=1
				if not covered.all(): # surfaces outside every boundary subset: always tested
					always_relevant.append(idx_surfs_per_object[index][~covered])
		if len(always_relevant):
			self.always_relevant = N.hstack(always_relevant).astype(int)
		else:
			self.always_relevant = N.array([], dtype=int)

		# find the largest bounding box
		self.minpoint, self.maxpoint = AABB(bounds)
		# Initialise the root node info used to build the tree.
		root_info = NodeInfo(minpoint=self.minpoint[:,None], maxpoint=self.maxpoint[:,None], level=0)
		root_info.bound_idx = N.arange(total_bounds)
		root_info.bad_refines = 0
		nodes_info = self.add_node(1, [root_info])
		n_nodes = len(self.nodes) # Number of nodes actively added to the tree
		node_idx = 0 # index of the currently allocated node.

		if self.fast == True:
			n_bounds = 12
		else:
			n_bounds = None
			
		building = True
		while building:
			if n_nodes + 2 > len(self.nodes): # room for two children, capacity doubles
				nodes_info = self.add_node(len(self.nodes), nodes_info)

			# Identify current node
			minpoint, maxpoint = nodes_info[node_idx].get_bounds()
				
			# find boundaries in this node, among those of the parent node only
			parent_idx = nodes_info[node_idx].bound_idx
			in_node = _overlaps(minpoints[:,parent_idx], maxpoints[:,parent_idx], minpoint, maxpoint)
			node_bounds = parent_idx[in_node]
			in_node_count = len(node_bounds)
			nodes_info[node_idx].bound_idx = None # release memory, not needed anymore

			# Set the current level:
			node_level = nodes_info[node_idx].get_level()

			if (in_node_count<=self.min_leaf) or (node_level>=self.max_depth):
				# make node a leaf:
				self.nodes[node_idx].flag = 3
				self.nodes[node_idx].surfaces_idxs = self._leaf_surfaces(bound_surfs, node_bounds)
			else:
				# find/determine split
				bounds_in_node = N.hstack((minpoints[:,node_bounds], maxpoints[:,node_bounds])) # order irrelevant, candidates are sorted
				split = self.determine_split(minpoint, maxpoint, minpoints[:,node_bounds], maxpoints[:,node_bounds], bounds_in_node, n_bounds=n_bounds, t_trav=self.t_trav, t_isec=self.t_isec, empty_bonus=self.empty_bonus)
				bad_refines = nodes_info[node_idx].bad_refines
				if split[0] != 3:
					# PBRT termination criteria: tolerate a few splits that are worse than not splitting.
					leaf_cost = self.t_isec*in_node_count
					if split[2] > leaf_cost:
						bad_refines += 1
					if (split[2] > 4.*leaf_cost and in_node_count < 16) or bad_refines >= 3:
						split = (3, in_node_count)
				if split[0] == 3:
					# make parent node a leaf:
					self.nodes[node_idx].flag = 3
					self.nodes[node_idx].surfaces_idxs = self._leaf_surfaces(bound_surfs, node_bounds)
				else:
					self.nodes[node_idx].flag = int(split[0])
					self.nodes[node_idx].split = split[1]
					self.nodes[node_idx].child = n_nodes

					# create child 1:
					maxpoint_split = N.copy(maxpoint)
					maxpoint_split[split[0]] = split[1]
					nodes_info[n_nodes].set_bounds(minpoint, maxpoint_split)
					nodes_info[n_nodes].set_level(node_level+1)
					nodes_info[n_nodes].bound_idx = node_bounds
					nodes_info[n_nodes].bad_refines = bad_refines

					# create child 2:
					minpoint_split = N.copy(minpoint)
					minpoint_split[split[0]] = split[1]
					nodes_info[n_nodes+1].set_bounds(minpoint_split, maxpoint)
					nodes_info[n_nodes+1].set_level(node_level+1)
					nodes_info[n_nodes+1].bound_idx = node_bounds
					nodes_info[n_nodes+1].bad_refines = bad_refines

					n_nodes += 2

			node_idx += 1
			building = node_idx != n_nodes

		# remove unused node data
		self.nodes = self.nodes[:node_idx]
		if self.debug:
			self.nodes_info = nodes_info[:node_idx]
		del nodes_info
		self._flatten()

		t1 = time.time()-t0
		logging.log(self.loglevel, f'build_time: {t1}s')
		logging.log(self.loglevel, f'maximum level{node_level}')
		self.build_time = t1
		logging.log(self.loglevel, 'Kd-Tree built')


	def _flatten(self):
		'''
		Flat array copy of the tree used by the traversal: per-node flag, split and child
		arrays, and the leaf surfaces in CSR form (leaf_surfs[leaf_ptr[n]:leaf_ptr[n+1]]).
		'''
		nn = len(self.nodes)
		self.node_flag = N.array([nd.flag for nd in self.nodes], dtype=N.int8)
		self.node_split = N.array([nd.split if nd.flag != 3 else 0. for nd in self.nodes], dtype=float)
		self.node_child = N.array([nd.child if nd.flag != 3 else -1 for nd in self.nodes], dtype=N.int64)
		counts = N.array([len(nd.surfaces_idxs) if nd.flag == 3 else 0 for nd in self.nodes], dtype=N.int64)
		self.leaf_ptr = N.zeros(nn+1, dtype=N.int64)
		N.cumsum(counts, out=self.leaf_ptr[1:])
		leaf_arrays = [nd.surfaces_idxs for nd in self.nodes if nd.flag == 3]
		self.leaf_surfs = N.concatenate(leaf_arrays).astype(N.int64) if len(leaf_arrays) else N.zeros(0, dtype=N.int64)

	def _leaf_pairs_to_keys(self, leaves, rays, nrays):
		'''
		Expand (leaf, ray) pairs (int64 arrays) into unique (surface, ray) pairs, encoded as
		surface*nrays + ray (sorted by surface, then ray).
		'''
		if len(leaves) == 0:
			return N.zeros(0, dtype=N.int64)
		starts = self.leaf_ptr[leaves]
		counts = self.leaf_ptr[leaves+1] - starts
		total = counts.sum()
		if total == 0:
			return N.zeros(0, dtype=N.int64)
		ends = N.cumsum(counts)
		offs = N.arange(total) - N.repeat(ends-counts, counts)
		surfs = self.leaf_surfs[N.repeat(starts, counts)+offs]
		return N.unique(surfs*nrays + N.repeat(rays, counts))

	@staticmethod
	def _leaf_surfaces(bound_surfs, idx):
		'''Unique surface indices (int array) enclosed by the boundaries listed in idx.'''
		if len(idx) == 0:
			return N.array([], dtype=int)
		return N.unique(N.concatenate([bound_surfs[i] for i in idx])).astype(int)

	def determine_split(self, minpoint_parent, maxpoint_parent, minpoints, maxpoints, bounds, n_bounds=None, t_trav=1., t_isec=1., empty_bonus=0.2):
		'''
		Surface Area Heuristic split selection, based on:
		https://pbr-book.org/3ed-2018/Primitives_and_Intersection_Acceleration/Kd-Tree_Accelerator

		All candidate planes (boundary min/max coordinates strictly inside the node) of all three
		axes are evaluated at once and the cheapest is kept.

		returns:
		- (axis, split value, cost) when a split candidate exists
		- (3, Ns) if there is no candidate: the node must be a leaf
		- n_bounds is to try to fix a number of tested splits per axis
		'''
		Ns = minpoints.shape[1]
		diag = (maxpoint_parent-minpoint_parent).ravel()
		S_inv = 1./(diag[0]*diag[1]+diag[1]*diag[2]+diag[2]*diag[0])

		best = None
		for a in N.argsort(diag)[::-1]: # largest axis first, wins ties
			lo, hi = minpoint_parent[a].item(), maxpoint_parent[a].item()
			cands = N.unique(bounds[a])
			cands = cands[(cands > lo) & (cands < hi)]
			if len(cands) == 0:
				continue
			if n_bounds is not None and n_bounds < len(cands):
				cands = cands[N.round(N.linspace(0, len(cands) - 1, n_bounds)).astype(int)]

			# As _overlaps(): a boundary touching the plane goes to its own side only, a flat one in it to both
			flat = N.sort(minpoints[a][minpoints[a] == maxpoints[a]])
			in_plane = N.searchsorted(flat, cands, side='right') - N.searchsorted(flat, cands, side='left')
			N_A = Ns - N.searchsorted(N.sort(maxpoints[a]), cands, side='right') + in_plane # maxpoint > b: above
			N_B = N.searchsorted(N.sort(minpoints[a]), cands, side='left') + in_plane # minpoint < b: below
			d0, d1 = diag[(a+1)%3], diag[(a+2)%3]
			p_A = S_inv*(d0*d1 + (hi-cands)*(d0+d1))
			p_B = S_inv*(d0*d1 + (cands-lo)*(d0+d1))
			b_e = N.where((N_A == 0) | (N_B == 0), empty_bonus, 0.)
			cost = t_trav + t_isec*(1.-b_e)*(p_A*N_A + p_B*N_B)

			i = N.argmin(cost)
			if best is None or cost[i] < best[2]:
				best = (int(a), cands[i], cost[i])

		if best is None:
			return 3, Ns
		return best

	def add_node(self, n, nodes_info):
		for i in range(n):
			self.nodes.append(Node())
			nodes_info.append(NodeInfo())
		return nodes_info			


	def traversal(self, bundle):
		'''
		Close to pure PBRT but the ray bundles have to test all potential surfaces in the relevant tree leaves simultaneously (ie. it is not checking the closest box first). This is due to the Tracer way of doing ray-tracing, surface by surface for whole bundles.

		Returns:
		any_inter - False if no ray can intersect any surface.
		surfaces_relevancy - list of n_surfs elements: None if surface s must be tested for all rays
			(surfaces without boundary), otherwise a sorted int array of the rays to test.
		'''
		t0 = time.time()

		nrays = bundle.get_num_rays()
		poss, dirs = bundle.get_vertices(), bundle.get_directions()
		inv_dirs = 1./dirs

		bounds = N.array([self.minpoint, self.maxpoint])
		inters, t_mins, t_maxs = self.intersect_bounds(poss, dirs, inv_dirs, bounds)
		any_inter = False
		key_chunks = [] # unique surface*nrays + ray keys, per batch of rays
		self.node_visits = 0 # (node, ray) steps of the last traversal

		if inters.any() or self.always_relevant.size > 0:
			# Level by level over the whole bundle: the frontier holds (node, ray, t_min, t_max)
			# entries, all advanced at once, so the Python work grows with the tree depth and
			# not with rays x nodes. Same branch rules as the PBRT per-ray traversal.
			ray_ids = N.flatnonzero(inters)
			P, D, ID = poss.ravel(), dirs.ravel(), inv_dirs.ravel() # [axis*nrays + ray]
			for c in range(0, len(ray_ids), self.traversal_chunk):
				r = ray_ids[c:c+self.traversal_chunk]
				node = N.zeros(len(r), dtype=N.int64)
				t_min, t_max = t_mins[r], t_maxs[r]
				while len(r):
					self.node_visits += len(r)
					flag = self.node_flag[node]
					leaf = flag == 3
					if leaf.any():
						key_chunks.append(self._leaf_pairs_to_keys(node[leaf], r[leaf], nrays))
						inner = ~leaf
						node, r, t_min, t_max, flag = node[inner], r[inner], t_min[inner], t_max[inner], flag[inner]
						if not len(r):
							break
					split_pos = self.node_split[node]
					idx = flag.astype(N.int64)*nrays + r
					pos = P[idx]
					t_plane = (split_pos-pos)*ID[idx]
					# Near child first: below the plane, or on it going down (or parallel).
					below = (pos < split_pos) | ((pos == split_pos) & (D[idx] <= 0.))
					c1 = self.node_child[node]
					near_only = (t_plane > t_max) | (t_plane <= 0.)
					far_only = ~near_only & (t_plane < t_min)
					to_near, to_far = ~far_only, ~near_only # both: each child, split at t_plane
					node = N.concatenate((c1[to_near] + ~below[to_near], c1[to_far] + below[to_far]))
					r = N.concatenate((r[to_near], r[to_far]))
					t_min, t_max = (N.concatenate((t_min[to_near], N.where(far_only, t_min, t_plane)[to_far])),
						N.concatenate((N.where(near_only, t_max, t_plane)[to_near], t_max[to_far])))
			any_inter = True

		# Sparse relevancy: per surface, the sorted indices of the rays to test.
		if len(key_chunks) > 1:
			keys = N.unique(N.concatenate(key_chunks))
		elif len(key_chunks) == 1:
			keys = key_chunks[0]
		else:
			keys = N.zeros(0, dtype=N.int64)
		del key_chunks
		surfs = keys // max(nrays, 1)
		rays = keys - surfs*nrays
		bounds = N.searchsorted(surfs, N.arange(self.n_surfs+1))
		surfaces_relevancy = [rays[bounds[k]:bounds[k+1]] for k in range(self.n_surfs)]
		for k in self.always_relevant.tolist():
			surfaces_relevancy[k] = None # no boundary: tested against every ray

		t1 = time.time()-t0
		logging.log(self.loglevel, f'traversal_time: {t1}s')
		return any_inter, surfaces_relevancy

	def intersect_bounds(self, poss, dirs, inv_dirs, bounds):
		neg_dirs = N.array(dirs<0, dtype=int)
		t_mins = N.zeros(poss.shape[1])
		t_maxs = N.ones(poss.shape[1])*N.inf

		for i in range(3):
			t_mins_i = (bounds[neg_dirs[i],i]-poss[i])*inv_dirs[i]
			t_maxs_i = (bounds[1-neg_dirs[i],i]-poss[i])*inv_dirs[i]
			swap = t_mins_i>t_maxs_i

			t_mins_i[swap], t_maxs_i[swap] = t_maxs_i[swap], t_mins_i[swap]
			t_mins = N.maximum(t_mins, t_mins_i) # about factor 5 improvement over N.amax of list
			t_maxs = N.minimum(t_maxs, t_maxs_i)

		inters = t_maxs>0
		inters[t_mins>t_maxs] = False
		return inters, t_mins, t_maxs

class Node(object):
	'''
	Lightweight object to keep nodes information in the Tree.
	node types: 
	- 0: interior x-split
	- 1: interior y-split
	- 2: interior z-split
	- 3: leaves
	If it is a leaf, it gets self.surfaces_idxs list with reference to surfaces indices in the assembly get_surfaces() output
	If it is an interior node, it gets a child.
	'''
	__slots__ = ('flag', 'split', 'child', 'surfaces_idxs')


class NodeInfo(object):
	__slots__ = ('minpoint', 'maxpoint', 'level', 'bound_idx', 'bad_refines')

	def __init__(self, minpoint=None, maxpoint=None, level=None):
		"""
		NodeInfo instances are used to keep track of the information when building the tree.
		"""
		self.set_bounds(minpoint, maxpoint)
		self.set_level(level)

	def set_level(self, level):
		self.level = level

	def get_level(self):
		return self.level

	def set_bounds(self, minpoint, maxpoint):
		self.minpoint = minpoint
		self.maxpoint = maxpoint

	def get_bounds(self):
		return [self.minpoint, self.maxpoint]
