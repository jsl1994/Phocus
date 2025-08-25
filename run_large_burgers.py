from iterative_solver import *
from process_output import *
import os
import pickle
import sys
import timeit


def Driver(package,u0s,bcs,dts,dxs,Timesteps,prime_package=None):
	# Define the path of the directory
	BENCHMARK = package[-1]
	leapfrog_path = get_leapfrog_path(package[-1])
	make_folders(leapfrog_path)

	laxfried_path = get_laxfried_path(package[-1])
	make_folders(laxfried_path)

	name = package[-1].capitalize()

	leapfrog_synth_solver,leapfrog_naive_solver,leapfrog_samples_solver = Compare_leapfrog(package)
	lax_friedrichs_synth_solver,lax_friedrichs_naive_solver,lax_friedrichs_samples_solver = Compare_lax_friedrichs(package)
	
	ours_leap_map = dict()
	naive_leap_map = dict()
	samples_leap_map = dict()

	ours_laxfried_map = dict()
	naive_laxfried_map = dict()
	samples_laxfried_map = dict()

	if prime_package is not None:
		CIR_path = get_CIR_path(package[-1])
		make_folders(CIR_path)
		ours_CIR_map = dict()
		naive_CIR_map = dict()
		samples_CIR_map = dict()
		CIR_synth_solver,CIR_naive_solver,CIR_samples_solver = Compare_CIR(prime_package)


	a=0
	b=0
	c=0
	d=0
	e=0


	strng = ""
	for u0 in u0s:
		NoiseCount = get_zonos_count()  
		u0_scalarized = scalarize_init_conds(u0)
		a += 1
		for bound_cond in bcs:
			strng = ""
			strng += "& " + bound_cond[0][0].capitalize() + "& " + str(return_range(u0[0]))
			b += 1
			for dt in dts:

				c += 1
				for dx in dxs:

					d += 1
					xrange_ = get_xrange(u0,dx)
					for Tsteps in Timesteps:

						strng += "& " + str(dx)+","+str(dt)+","+str(Tsteps) + " &"
						e += 1

						#LAX FRIEDRICHS
						try:
							print("\nLax Friedrichs")
							samples_laxfried = lax_friedrichs_samples_solver(u0_scalarized,Tsteps,dt,dx,bound_cond)
							samples_tvb = total_variation_bound_samples(samples_laxfried[-1])
							print("samples_tvb_lax_friedrichs ",samples_tvb)
							samples_laxfried = intervalize_samples(samples_laxfried)


						except:
							samples_laxfried = None

						samples_laxfried_map[(a,b,c,d,e)]=samples_laxfried
						
						
						try:
							start = timeit.default_timer()
							ours_laxfried = lax_friedrichs_synth_solver(u0,Tsteps,dt,dx,bound_cond)
							stop = timeit.default_timer()
							our_lf_time = stop-start
							print("time :",our_lf_time)
							our_tvb = total_variation_bound(ours_laxfried[-1]).sup
							print("our_tvb_lax_friedrichs ",our_tvb)
							#print("our memory lax friedrichs ",sys.getsizeof(ours_laxfried))
							ours_laxfried = intervalize(ours_laxfried) #will be a list of lists
							our_lax_friedrichs_width_ratio = compute_width_ratios(ours_laxfried,samples_laxfried)
							print("our ratio to samples for lax friedrichs ",our_lax_friedrichs_width_ratio)
							ours_laxfried_CFL = first_CFL_violation(ours_laxfried,dx,dt,BENCHMARK)
							print("our first CFL violation",ours_laxfried_CFL)


						except:
							ours_laxfried = None
						
						ours_laxfried_map[(a,b,c,d,e)]=ours_laxfried
						#clear_zonos()
						reset_zonos(NoiseCount)

						try:
							fail()
							start = timeit.default_timer()
							naive_laxfried = lax_friedrichs_naive_solver(u0,Tsteps,dt,dx,bound_cond)
							stop = timeit.default_timer()
							naive_lf_time = stop-start
							print("time :",naive_lf_time)
							naive_tvb = total_variation_bound(naive_laxfried[-1]).sup
							print("naive_tvb_lax_friedrichs ",naive_tvb)
							#print("naive memory lax friedrichs ",sys.getsizeof(naive_laxfried))
							naive_laxfried = intervalize(naive_laxfried)
							naive_lax_friedrichs_width_ratio = compute_width_ratios(naive_laxfried,samples_laxfried)
							print("naive ratio to samples for lax friedrichs ",naive_lax_friedrichs_width_ratio)
							naive_laxfried_CFL = first_CFL_violation(naive_laxfried,dx,dt,BENCHMARK)
							print("naive first CFL violation",naive_laxfried_CFL)

						except:
							naive_laxfried = None
							naive_tvb = "X"
							naive_lax_friedrichs_width_ratio = "X"
							naive_laxfried_CFL = "X"
							naive_lf_time = "X"


						naive_laxfried_map[(a,b,c,d,e)]=naive_laxfried
						#clear_zonos()
						reset_zonos(NoiseCount)
						
						try:					
							inclusion_count = compute_inclusions(ours_laxfried,naive_laxfried)
							print("number of times our mesh bound is inside naive for lax friedrichs ",inclusion_count)
						except:
							inclusion_count = "X"

						#clear_zonos()



						try:
							lax_fried_strng = strng + str_(inclusion_count) + " & " 
							lax_fried_strng += str_(our_lax_friedrichs_width_ratio) + " & "	
							lax_fried_strng += str_(naive_lax_friedrichs_width_ratio) + " & "	
							lax_fried_strng += str_(our_tvb) + " & "
							lax_fried_strng += str_(naive_tvb) + " & "	
							lax_fried_strng += str_(ours_laxfried_CFL) + " & "								
							lax_fried_strng += str_(naive_laxfried_CFL) + " & "	

							lax_fried_strng += str_(our_lf_time) + " & "	
							lax_fried_strng += str_(naive_lf_time) +"\\\\"
							print(lax_fried_strng)
						except:
							pass
												

						title_ = name + " Lax-Friedrichs"
						fig_title = name + "_lax_friedrichs_" + "dt"+ str_pt(dt)+str("_dx")+str_pt(dx)+str("_tsteps")+str(Tsteps)
						savepath = os.path.join(laxfried_path,fig_title)
						plot_(ours_laxfried,naive_laxfried,samples_laxfried,xrange_,Tsteps,title_,savepath,False)




	
















def LargeBurgers():
	print("\nBurgers")
	package = burgers_package
	fn = lambda x : -0.015*(x*(x-15)) if x < 15.01 else 0.0 
	eps_vals = [0.05] 
	xs = list(np.linspace(0.,38.,20))
	u0s = [get_init_val(fn,xs,eps) for eps in eps_vals]
	bcs = [["dirichlet"]]
	dts = [1.]
	dxs = [xs[1]]
	Timesteps = [280]

	Driver(package,u0s,bcs,dts,dxs,Timesteps)


LargeBurgers()





