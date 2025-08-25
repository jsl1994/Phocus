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

					
						#LEAPFROG
						print("\nLeapfrog")
						reset_zonos(NoiseCount)

						try:

							samples_leap = leapfrog_samples_solver(u0_scalarized,Tsteps,dt,dx,bound_cond)
							samples_tvb_leap = total_variation_bound_samples(samples_leap[-1])
							print("samples_tvb_leap ",samples_tvb_leap)
							samples_leap = intervalize_samples(samples_leap)


						except:
							samples_leap = None

						samples_leap_map[(a,b,c,d,e)]=samples_leap

						reset_zonos(NoiseCount)



						try:
							start = timeit.default_timer()
							ours_leap = leapfrog_synth_solver(u0,Tsteps,dt,dx,bound_cond)
							stop = timeit.default_timer()
							our_leap_time = stop-start
							print("time :",our_leap_time)
							our_tvb_leap = total_variation_bound(ours_leap[-1]).sup
							print("our_tvb_leap ",our_tvb_leap)
							ours_leap = intervalize(ours_leap) #will be a list of lists
							our_leapfrog_width_ratio = compute_width_ratios(ours_leap,samples_leap)
							print("our ratio to samples for leapfrog ",our_leapfrog_width_ratio)
							our_leap_CFL = first_CFL_violation(ours_leap,dx,dt,BENCHMARK)
							print("our first CFL violation",our_leap_CFL)

						except:
							print("ours failed")
							ours_leap = None
						
						ours_leap_map[(a,b,c,d,e)]=ours_leap

						reset_zonos(NoiseCount)

						try:
							start = timeit.default_timer()
							naive_leap = leapfrog_naive_solver(u0,Tsteps,dt,dx,bound_cond)
							stop = timeit.default_timer()
							naive_leap_time = stop-start
							print("time :",naive_leap_time)
							naive_tvb_leap = total_variation_bound(naive_leap[-1]).sup
							print("naive_tvb_leap ",naive_tvb_leap)
							naive_leap = intervalize(naive_leap)
							naive_leap_width_ratio = compute_width_ratios(naive_leap,samples_leap)
							print("naive ratio to samples for leap ",naive_leap_width_ratio)
							naive_leap_CFL = first_CFL_violation(naive_leap,dx,dt,BENCHMARK)
							print("Naive first CFL violation",naive_leap_CFL)

						except:
							print("naive leapfrog failed")
							naive_leap = None
							naive_tvb_leap = "X"
							naive_leap_width_ratio = "X"
							naive_leap_CFL = "X"
							naive_leap_time = "X"

						naive_leap_map[(a,b,c,d,e)]=naive_leap

						reset_zonos(NoiseCount)

						try:					
							leap_inclusion_count = compute_inclusions(ours_leap,naive_leap)
							print("number of times our mesh bound is inside naive for leapfrog ",leap_inclusion_count)
						except:
							leap_inclusion_count = "X"
					
		
						try:
							leap_strng = strng + str_(leap_inclusion_count) + " & " 
							leap_strng += str_(our_leapfrog_width_ratio) + " & "	
							leap_strng += str_(naive_leap_width_ratio) + " & "	
							leap_strng += str_(our_tvb_leap) + " & "
							leap_strng += str_(naive_tvb_leap) + " & "	
							leap_strng += str_(our_leap_CFL) + " & "								
							leap_strng += str_(naive_leap_CFL) + " & "	

							leap_strng += str_(our_leap_time) + " & "	
							leap_strng += str_(naive_leap_time) +"\\\\"
							print(leap_strng)
						except:
							pass
										


						title_ = name + " Leapfrog"
						fig_title = name + "_leapfrog_" + "dt"+ str_pt(dt)+str("_dx")+str_pt(dx)+str("_tsteps")+str(Tsteps)
						savepath = os.path.join(leapfrog_path,fig_title)
						plot_(ours_leap,naive_leap,samples_leap,xrange_,Tsteps,title_,savepath,False)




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
	dts = [.25]
	dxs = [xs[1]]
	Timesteps = [20] 

	Driver(package,u0s,bcs,dts,dxs,Timesteps)


cubic()


