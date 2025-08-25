from experiment import *

def LWR():
	print("\nLWR")
	package = LWR_package
	prime_package = LWR_prime_package
	fn = lambda x : -0.015*(x*(x-15)) if x < 15.01 else 0.0 

	eps_vals = [0.07] 
	xs = list(np.linspace(0.,38.,20))
	u0s = [get_init_val(fn,xs,eps) for eps in eps_vals]
	bcs = [["periodic"]]
	dts = [0.275]
	dxs = [xs[1]]
	Timesteps = [25]

	Driver(package,u0s,bcs,dts,dxs,Timesteps,prime_package)


LWR()
