"""
Open saved simulations in the interactive explorer, without tracing again:

	python -m tracer.CoIn_rendering.explore run.tracer [--resolution 20] [--rays] [--max-rays 300]

The file is one written by ray_trace_utils.simulation_data_io.save_simulation() or by the
explorer (File > Save simulation...). Loading runs code (pickle): open only files you trust.
"""
import argparse

def main(argv=None):
	from ray_trace_utils.simulation_data_io import load_simulation
	p = argparse.ArgumentParser(description='Open a saved Tracer simulation in the interactive explorer.')
	p.add_argument('file', help='simulation file (save_simulation(), File > Save simulation...)')
	p.add_argument('--resolution', type=int, default=None, help='fluxmap resolution (default: each geometry\'s)')
	p.add_argument('--rays', action='store_true', help='draw the rays (if they were saved)')
	p.add_argument('--max-rays', type=int, default=300, help='source rays drawn, with their descendants')
	p.add_argument('--title', default=None)
	args = p.parse_args(argv)
	sim = load_simulation(args.file)
	kw = dict(resolution=args.resolution, title=args.title or 'Tracer: %s' % args.file)
	if args.rays:
		kw.update(rays=True, max_rays=args.max_rays)
	return sim.explore(**kw)

if __name__ == '__main__':
	main()
