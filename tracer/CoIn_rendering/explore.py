"""
Open saved simulations, or exported results, in the interactive explorer without tracing again:

	python -m tracer.CoIn_rendering.explore run.tracer [--resolution 20] [--rays] [--max-rays 300]
	python -m tracer.CoIn_rendering.explore scene.vtm

A .tracer file is a simulation written by ray_trace_utils.simulation_data_io.save_simulation()
or by the explorer (File > Save simulation...): everything can be explored again. Loading it
runs code (pickle): open only files you trust.

Other files (.vtm, .vtp, .glb, .ply, .obj, .stl) are exports (ray_trace_utils.scene_export,
the explorer's Export 3D...), opened as results only (see results.py): the fluxmaps and
spectra exported, without what needs the simulation (greyed out). They are data only.
"""
import argparse
import os

def main(argv=None):
	p = argparse.ArgumentParser(description='Open a saved Tracer simulation (.tracer) or exported results '
		'(.vtm, .vtp, .glb, .ply, .obj, .stl) in the interactive explorer.')
	p.add_argument('file', help='simulation file (save_simulation(), File > Save simulation...) or 3D export')
	p.add_argument('--resolution', type=int, default=None, help='fluxmap resolution (default: each geometry\'s; '
		'simulations only)')
	p.add_argument('--rays', action='store_true', help='draw the rays (if they were saved; simulations only)')
	p.add_argument('--max-rays', type=int, default=300, help='source rays drawn, with their descendants')
	p.add_argument('--title', default=None)
	args = p.parse_args(argv)
	from ray_trace_utils.mesh_io import FORMATS
	if os.path.splitext(args.file)[1].lower() in FORMATS:
		from tracer.CoIn_rendering.results import load_results
		scene = load_results(args.file)
		return scene.explore(title=args.title or 'Tracer results: %s' % args.file)
	from ray_trace_utils.simulation_data_io import load_simulation
	sim = load_simulation(args.file)
	kw = dict(resolution=args.resolution, title=args.title or 'Tracer: %s' % args.file)
	if args.rays:
		kw.update(rays=True, max_rays=args.max_rays)
	return sim.explore(**kw)

if __name__ == '__main__':
	main()
