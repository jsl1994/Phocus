from experiment import *


#this script corresponds to the smaller (less timesteps) version of Burgers
def Burgers():
	print("\nBurgers")
	package = burgers_package
	prime_package = burgers_prime_package
	fn = lambda x : -0.015*(x*(x-15)) if x < 15.01 else 0.0 
	eps_vals = [0.05] 
	xs = list(np.linspace(0.,40.,20))
	u0s = [get_init_val(fn,xs,eps) for eps in eps_vals]
	bcs = [["periodic"]]
	dts = [1.]
	dxs = [xs[1]]
	Timesteps = [25]

	Driver(package,u0s,bcs,dts,dxs,Timesteps,prime_package)


Burgers()
