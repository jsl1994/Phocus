from finite_difference_schemes import *


# This method corresponds to the pseudocode for the entire lax friedrichs solver specialized for a given PDE.

# Since a problem instance involves a FD scheme, a boundary condition, a flux function, dt and dx, we need this function to combine all of them together

# (The code for just the lax friedrichs FD scheme is contained in finite_difference_schemes.py)

# The lax_friedrichs_stencil input already has the flux function built in (it has been specialized through partial evaluation).

def lax_friedrichs_solver(u0,Timesteps,dt,dx,bound_cond,lax_friedrichs_stencil): 
	L = len(u0)
	u = [[None for j in range(L)] for i in range(Timesteps+1)] #the entire solution tensor: covers all time steps and all spatial points 
	u[0] = u0
	K = (dt/dx)*0.5
	for t in range(0, Timesteps):
		#print("step ", t)
		for x in range(1, L-1):
			u[t+1][x] = lax_friedrichs_stencil(u[t][x+1],u[t][x-1],K) 

		if bound_cond[0] == "periodic":
			u[t+1][0] = lax_friedrichs_stencil(u[t][1],u[t][-1],K) 
			u[t+1][-1] =  lax_friedrichs_stencil(u[t][0],u[t][-2],K) 

		elif bound_cond[0] == "dirichlet":
			u[t+1][0] = u[t][0] 
			u[t+1][-1] = u[t][-1] 
		else:
			raise Exception


	return u





# This method corresponds to the pseudocode for the entire leapfrog solver specialized for a given PDE.

# Since a problem instance involves a FD scheme, a boundary condition, a flux function, dt and dx, we need this function to combine all of them together

# (The code for just the leapfrog FD scheme is contained in finite_difference_schemes.py)

# The leapfrog_stencil input already has the flux function built in (it has been specialized through partial evaluation).

def leapfrog_solver(u0,Timesteps,dt,dx,bound_cond,leapfrog_stencil):
	L = len(u0)
	u = [[None for j in range(L)] for i in range(Timesteps+1)] #the entire solution tensor: covers all time steps and all spatial points 
	u[0] = u0
	K = dt/dx

	# The first timestep must be treated differently (since leapfrog is a second order method)
	# Here we use lax friedrichs for just the first timestep
	for x in range(1,L-1):
		u[1][x] = leapfrog_stencil.step0(u[0][x+1],u[0][x-1],K)

		if bound_cond[0] == "periodic":
			u[1][0] = leapfrog_stencil.step0(u[0][1],u[0][-1],K) 
			u[1][-1] =  leapfrog_stencil.step0(u[0][0],u[0][-2],K) 

		elif bound_cond[0] == "dirichlet":
			u[1][0] = u[0][0]#bound_cond[1][0]
			u[1][-1] = u[0][-1]#bound_cond[1][1]
		else:
			raise Exception

	for t in range(1, Timesteps):
		for x in range(1, L-1):
			u[t+1][x] = leapfrog_stencil(u[t-1][x],u[t][x+1],u[t][x-1],K) 

		if bound_cond[0] == "periodic":
			u[t+1][0] = leapfrog_stencil(u[t-1][0],u[t][1],u[t][-1],K) 
			u[t+1][-1] =  leapfrog_stencil(u[t-1][-1],u[t][0],u[t][-2],K)

		elif bound_cond[0] == "dirichlet":
			u[t+1][0] = u[t][0]  
			u[t+1][-1] = u[t][-1] 

		else:
			raise Exception

	return u



def CIR_solver(u0,Timesteps,dt,dx,bound_cond,CIR_stencil):
	L = len(u0)
	u = [[None for j in range(L)] for i in range(Timesteps+1)] #the entire solution tensor: covers all time steps and all spatial points 
	u[0] = u0
	K = dt/dx
	for t in range(0, Timesteps):
		for x in range(1, L-1):
			u[t+1][x] = CIR_stencil(u[t][x],u[t][x+1],u[t][x-1],K)  

		if bound_cond[0] == "periodic":
			u[t+1][0] = CIR_stencil(u[t][x],u[t][1],u[t][-1],K)   
			u[t+1][-1] =  CIR_stencil(u[t][x],u[t][0],u[t][-2],K)  

		elif bound_cond[0] == "dirichlet":
			u[t+1][0] = u[t][0] 
			u[t+1][-1] = u[t][-1]  

		else:
			raise Exception

	return u


def Compare_lax_friedrichs(package):
	lax_friedrichs_synth,lax_friedrichs_naive,lax_friedrichs_samples = partial_evaluator_lax_friedrichs(package)
	lax_friedrichs_synth_solver = lambda u0,Timesteps,dt,dx,bound_cond : lax_friedrichs_solver(u0,Timesteps,dt,dx,bound_cond,lax_friedrichs_synth)
	lax_friedrichs_naive_solver = lambda u0,Timesteps,dt,dx,bound_cond : lax_friedrichs_solver(u0,Timesteps,dt,dx,bound_cond,lax_friedrichs_naive) 
	lax_friedrichs_samples_solver = lambda u0,Timesteps,dt,dx,bound_cond : lax_friedrichs_solver(u0,Timesteps,dt,dx,bound_cond,lax_friedrichs_samples) 
	return (lax_friedrichs_synth_solver,lax_friedrichs_naive_solver,lax_friedrichs_samples_solver)

def Compare_leapfrog(package):
	leapfrog_synth,leapfrog_naive,leapfrog_samples = partial_evaluator_leapfrog(package)
	leapfrog_synth_solver = lambda u0,Timesteps,dt,dx,bound_cond : leapfrog_solver(u0,Timesteps,dt,dx,bound_cond,leapfrog_synth)
	leapfrog_naive_solver = lambda u0,Timesteps,dt,dx,bound_cond : leapfrog_solver(u0,Timesteps,dt,dx,bound_cond,leapfrog_naive) 
	leapfrog_samples_solver = lambda u0,Timesteps,dt,dx,bound_cond : leapfrog_solver(u0,Timesteps,dt,dx,bound_cond,leapfrog_samples) 
	return (leapfrog_synth_solver,leapfrog_naive_solver,leapfrog_samples_solver)


def Compare_CIR(package):
	CIR_synth,CIR_naive,CIR_samples = partial_evaluator_CIR(package)
	CIR_synth_solver = lambda u0,Timesteps,dt,dx,bound_cond : CIR_solver(u0,Timesteps,dt,dx,bound_cond,CIR_synth)
	CIR_naive_solver = lambda u0,Timesteps,dt,dx,bound_cond : CIR_solver(u0,Timesteps,dt,dx,bound_cond,CIR_naive) 
	CIR_samples_solver = lambda u0,Timesteps,dt,dx,bound_cond : CIR_solver(u0,Timesteps,dt,dx,bound_cond,CIR_samples) 
	return (CIR_synth_solver,CIR_naive_solver,CIR_samples_solver)



