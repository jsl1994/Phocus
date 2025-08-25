from experiment import *

def trilinear():
	print("\nTrilinear")
	package = trilinear_flux_package

	BENCHMARK = package[-1]
	fn = lambda x : -0.015*(x*(x-15)) if x < 15.01 else 0.0

	eps_vals = [0.1]
	xs = list(np.linspace(0.,38.,20))


	u0s = [get_init_val(fn,xs,eps) for eps in eps_vals]
	bcs = [["periodic"]]
	dts = [.5]
	dxs = [xs[1]]

	Timesteps = [35]

	Driver(package,u0s,bcs,dts,dxs,Timesteps)


trilinear()
