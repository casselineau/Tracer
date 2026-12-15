import numpy as N

def save_hist_data_csv(hist, bins, hist_label, bins_label, info_header, saveloc, separator=','):
    '''
    Exports a fluxmap in .csv format
    :param hist:
    :param bins:
    :return:
    '''
    dims = hist.ndim
    if dims == 1:
        bins_x = bins
    if dims == 2:
        bins_x = bins[0]
        bins_y = bins[1]
    print (hist_label)
    # Write fluxmap to file
    with open(saveloc, 'w') as fo:
        fo.write(info_header)
        fo.write('\n')
        if dims == 2:
            fo.write('bins_x:'+separator+bins_label[0])
        else:
            fo.write('bins_x:'+separator+bins_label)
        fo.write('\n')
        for e in bins_x:
            fo.write(str(e) + separator)
        fo.write('\n')
        if dims == 2: # if it is a 2 D histogram
            fo.write('bins_y:'+separator+bins_label[1])
            fo.write('\n')
            for e in bins_y:
                fo.write(str(e) + separator)
            fo.write('\n')
            fo.write('data:'+separator+hist_label)
            fo.write('\n')
            for l in range(hist.shape[0]):
                for f in hist[l]:
                    fo.write(str(f) + separator)
                fo.write('\n')
        else:
            fo.write('data:'+separator+hist_label)
            fo.write('\n')
            for f in hist:
                fo.write(str(f) + separator)

def load_hist_data_csv(fluxmap_file, separator=','):
    with open(fluxmap_file, 'r') as fo:
        data = fo.readlines()

    print('Data information:\n', data[0]) # Info header
    bins = []
    bins_label = []
    load_data = []
    for i, b in enumerate(data[1:]):
        if 'bins_' in b:
            bins_label.append(b.split(separator)[-1])
            bins.append(N.array(data[i+2].split(separator)[:-1], dtype=float))
        if 'data' in b:
            data_label = b.split(separator)[-1]
            if len(bins) == 1:
                load_data = N.array(data[i+2].split(separator)[:-1], dtype=float)
            if len(bins) == 2:
                for j in range(len(bins[0])-1):
                    load_data.append([d for d in N.array(data[i+2+j].split(separator)[:-1], dtype=float)])
    if len(bins) == 1:
        bins = bins[0]
        bins_label = bins_label[0]
    else:
        load_data = N.array(load_data)
    return bins, load_data, bins_label, data_label
# ---------------------------------------------------------------- whole simulations

SIMULATION_FORMAT = 'tracer-simulation'
SIMULATION_VERSION = 1
SIMULATION_EXTENSION = '.tracer'

class Simulation(object):
	"""
	A loaded simulation (see load_simulation()): engine (the TracerEngine with its assembly,
	the hits recorded by the optics, the ray tree and the acceleration tree when they were
	traced), groups (dict name: list of surfaces, objects or assemblies of the engine, as
	given to Renderer.explore()), info (dict: notes saved with it) and saved (time).
	"""
	def __init__(self, engine, groups=None, info=None, saved=None):
		self.engine, self.groups, self.info, self.saved = engine, groups or {}, info or {}, saved

	def explore(self, **kw):
		"""Open the traced scene in the interactive explorer (Renderer.explore()), with its groups."""
		from tracer.CoIn_rendering.rendering import Renderer
		kw.setdefault('groups', self.groups or None)
		return Renderer(self.engine, axes=kw.pop('axes', True)).explore(**kw)

def save_simulation(path, engine, groups=None, info=None, rays=True, compresslevel=3):
	'''
	Save a traced simulation, to look at it again without tracing (load_simulation(), or
	python -m tracer.CoIn_rendering.explore <file>): the engine with its assembly, the hits
	recorded by the optics (fluxmaps, spectra, directions), the ray tree (rays=False: left
	out, a much smaller file, the viewer then draws no rays) and the acceleration tree.

	Arguments:
	path - the file (gzip-compressed pickle; extension .tracer suggested).
	engine - the TracerEngine after ray_tracer().
	groups - optional dict name: list of surfaces, objects or assemblies of the engine
		(the explorer's groups, keys 1-9).
	info - optional dict of notes (strings, numbers) saved with it.

	The file holds Python objects (pickle): it is read back by the same (or a compatible)
	version of Tracer, and loading runs code, so load only files from people you trust.
	Returns the path.
	'''
	import gzip, pickle, time
	tree = getattr(engine, 'tree', None)
	if not rays and tree is not None:
		from tracer.trace_tree import RayTree
		engine.tree = RayTree() # no rays
	try:
		doc = dict(format=SIMULATION_FORMAT, version=SIMULATION_VERSION, saved=time.time(), info=dict(info or {}),
			engine=engine, groups=dict(groups or {}))
		with gzip.open(path, 'wb', compresslevel=compresslevel) as f:
			pickle.dump(doc, f, protocol=pickle.HIGHEST_PROTOCOL)
	finally:
		if not rays and tree is not None:
			engine.tree = tree
	return path

def load_simulation(path):
	'''
	A simulation saved by save_simulation(): a Simulation (engine, groups, info, saved).
	Loading a pickle runs code: load only files you trust.

		sim = load_simulation('run.tracer')
		sim.explore()                       # or Renderer(sim.engine).explore(...)
	'''
	import gzip, pickle
	with gzip.open(path, 'rb') as f:
		doc = pickle.load(f)
	if not isinstance(doc, dict) or doc.get('format') != SIMULATION_FORMAT:
		raise ValueError('%s is not a Tracer simulation file' % path)
	if doc.get('version', 0) > SIMULATION_VERSION:
		raise ValueError('%s: simulation file version %s, this Tracer reads up to %s'
			% (path, doc['version'], SIMULATION_VERSION))
	return Simulation(doc['engine'], doc.get('groups'), doc.get('info'), doc.get('saved'))
