from experiment import *

def chezy(): #also called flood height
	print("\nChezy")
	package = chezy_package
	prime_package = chezy_prime_package
	fn = lambda x : -0.015*(x*(x-15))+1 if x < 15.01 else 1

	eps_vals = [0.075]
	xs = list(np.linspace(0.,38.,20))
	u0s = [get_init_val(fn,xs,eps) for eps in eps_vals]
	bcs = [["periodic"]]
	dts = [.5]
	dxs = [xs[1]]
	Timesteps = [40]

	Driver(package,u0s,bcs,dts,dxs,Timesteps)


chezy()
