from iterative_solver import *
from process_output import *
import os
import pickle
import sys
import timeit


def Driver(package,u0s,bcs,dts,dxs,Timesteps,prime_package=None):
	BENCHMARK = package[-1]
	# Define the path of the directory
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

																				

						#UPWINDING / CIR
						if prime_package is not None:
							print("\nCIR/Upwinding")
							try:
								samples_CIR = CIR_samples_solver(u0_scalarized,Tsteps,dt,dx,bound_cond)
								samples_tvb_CIR = total_variation_bound_samples(samples_CIR[-1])
								print("samples_tvb_CIR ",samples_tvb_CIR)
								samples_CIR = intervalize_samples(samples_CIR)


							except:
								samples_CIR = None


							samples_CIR_map[(a,b,c,d,e)]=samples_CIR
							#clear_zonos()
							reset_zonos(NoiseCount)


							try:
								start = timeit.default_timer()
								ours_CIR = CIR_synth_solver(u0,Tsteps,dt,dx,bound_cond)
								stop = timeit.default_timer()
								our_CIR_time = stop-start
								print("time :",our_CIR_time)
								our_tvb_CIR = total_variation_bound(ours_CIR[-1]).sup
								print("our_tvb_CIR ",our_tvb_CIR)
								ours_CIR = intervalize(ours_CIR) #will be a list of lists
							
								our_CIR_width_ratio = compute_width_ratios(ours_CIR,samples_CIR)
								print("our ratio to samples for Upwinding ",our_CIR_width_ratio)
								our_CIR_CFL = first_CFL_violation(ours_CIR,dx,dt,BENCHMARK)
								print("our first CFL violation",our_CIR_CFL)

							except:
								ours_CIR = None
							
							ours_CIR_map[(a,b,c,d,e)]=ours_CIR
							#clear_zonos()
							reset_zonos(NoiseCount)

							try:
								start = timeit.default_timer()
								naive_CIR = CIR_naive_solver(u0,Tsteps,dt,dx,bound_cond)
								stop = timeit.default_timer()
								naive_CIR_time = stop-start
								print("time :",naive_CIR_time)
								naive_tvb_CIR = total_variation_bound(naive_CIR[-1]).sup
								print("naive_tvb_CIR ",naive_tvb_CIR)
								naive_CIR = intervalize(naive_CIR)

								naive_CIR_width_ratio = compute_width_ratios(naive_CIR,samples_CIR)
								print("naive ratio to samples for Upwinding ",naive_CIR_width_ratio)
								naive_CIR_CFL = first_CFL_violation(naive_CIR,dx,dt,BENCHMARK)
								print("Naive first CFL violation",naive_CIR_CFL)

							except:
								naive_CIR = None

							naive_CIR_map[(a,b,c,d,e)]=naive_CIR
							#clear_zonos()
							reset_zonos(NoiseCount)

							try:					
								CIR_inclusion_count = compute_inclusions(ours_CIR,naive_CIR)
								print("number of times our mesh bound is inside naive for CIR ",CIR_inclusion_count)
							except:
								CIR_inclusion_count = "X"


							try:
								CIR_strng = strng + str_(CIR_inclusion_count) + " & " 
								CIR_strng += str_(our_CIR_width_ratio) + " & "	
								CIR_strng += str_(naive_CIR_width_ratio) + " & "	
								CIR_strng += str_(our_tvb_CIR) + " & "
								CIR_strng += str_(naive_tvb_CIR) + " & "	
								CIR_strng += str_(our_CIR_CFL) + " & "								
								CIR_strng += str_(naive_CIR_CFL) + " & "	

								CIR_strng += str_(our_CIR_time) + " & "	
								CIR_strng += str_(naive_CIR_time) +"\\\\"
								print(CIR_strng)
							except:
								pass



							title_ = name + " CIR "
							fig_title = name + "_CIR_" + "dt"+ str_pt(dt)+str("_dx")+str_pt(dx)+str("_tsteps")+str(Tsteps)
							savepath = os.path.join(CIR_path,fig_title)
							plot_(ours_CIR,naive_CIR,samples_CIR,xrange_,Tsteps,title_,savepath,False,False)



	return












def cubic():
	print("\nCubic")
	package = cubic_flux_package
	prime_package = cubic_prime_package
	fn = lambda x : -0.015*(x*(x-15)) if x < 15.01 else 0.0 
	eps_vals = [0.1] 
	xs = list(np.linspace(0.,38.,20))
	u0s = [get_init_val(fn,xs,eps) for eps in eps_vals]
	bcs = [["periodic"]]
	dts = [.175]
	dxs = [xs[1]]
	Timesteps = [15] 

	Driver(package,u0s,bcs,dts,dxs,Timesteps,prime_package)


cubic()


