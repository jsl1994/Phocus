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

						strng += "& " + str_(dx,3)+","+str_(dt)+","+str(Tsteps) + " &"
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

							start = timeit.default_timer()
							naive_laxfried = lax_friedrichs_naive_solver(u0,Tsteps,dt,dx,bound_cond)
							stop = timeit.default_timer()
							naive_lf_time = stop-start
							print("time :",naive_lf_time)
							naive_tvb = total_variation_bound(naive_laxfried[-1]).sup
							print("naive_tvb_lax_friedrichs ",naive_tvb)

							naive_laxfried = intervalize(naive_laxfried)
							naive_lax_friedrichs_width_ratio = compute_width_ratios(naive_laxfried,samples_laxfried)
							print("naive ratio to samples for lax friedrichs ",naive_lax_friedrichs_width_ratio)
							naive_laxfried_CFL = first_CFL_violation(naive_laxfried,dx,dt,BENCHMARK)
							print("naive first CFL violation",naive_laxfried_CFL)

						except:
							print("naive Lax Friedrichs failed")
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
						fig_title = name + "_lax_friedrichs_" + "dt"+ str_pt(dt)+str("_dx")+str_pt(str_(dx,3))+str("_tsteps")+str(Tsteps)
						savepath = os.path.join(laxfried_path,fig_title)
						plot_(ours_laxfried,naive_laxfried,samples_laxfried,xrange_,Tsteps,title_,savepath,True)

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
						#clear_zonos()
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
						#clear_zonos()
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
						#clear_zonos()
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
						fig_title = name + "_leapfrog_" + "dt"+ str_pt(dt)+str("_dx")+str_pt(str_(dx,3))+str("_tsteps")+str(Tsteps)
						savepath = os.path.join(leapfrog_path,fig_title)
						plot_(ours_leap,naive_leap,samples_leap,xrange_,Tsteps,title_,savepath,False)


								
						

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
							fig_title = name + "_CIR_" + "dt"+ str_pt(dt)+str("_dx")+str_pt(str_(dx,3))+str("_tsteps")+str(Tsteps)
							savepath = os.path.join(CIR_path,fig_title)
							plot_(ours_CIR,naive_CIR,samples_CIR,xrange_,Tsteps,title_,savepath,False,False)




	return ours_leap_map, naive_leap_map, samples_leap_map,ours_laxfried_map,naive_laxfried_map,samples_laxfried_map







