from experiment import *

def BL():
	print("\nBuckley Leverett")
	package = buckleyleverett_flux_package
	fn = lambda x : 100*np.sin(0.0001*x) 
	eps_vals = [0.05]
	xs = list(np.linspace(0.,38.,20))
	u0s = [get_init_val(fn,xs,eps) for eps in eps_vals]
	bcs = [["periodic"]]
	dts = [.35]
	dxs = [xs[1]]
	Timesteps = [30] 

	Driver(package,u0s,bcs,dts,dxs,Timesteps)

BL()
