from helpers import *
from finite_difference_schemes import *
from iterative_solver import *
import os
import matplotlib.pyplot as plt
from cfl_checks import *
from matplotlib.markers import MarkerStyle
from matplotlib.ticker import (AutoMinorLocator, MultipleLocator)

def get_leapfrog_path(package_name):
	cwd = os.getcwd()
	leapfrog_path = os.path.join(cwd,package_name+"_leapfrog")
	return leapfrog_path


def get_laxfried_path(package_name):
	cwd = os.getcwd()
	laxfried_path = os.path.join(cwd,package_name+"_lax_friedrichs")
	return laxfried_path



def get_CIR_path(package_name):
	cwd = os.getcwd()
	CIR_path = os.path.join(cwd,package_name+"_CIR")
	return CIR_path



def make_folders(pth):
	if not os.path.exists(pth):
		os.makedirs(pth)
	os.system("touch " + pth)



def intervalize(u):
	return [[(float(j.bounds.inf),float(j.bounds.sup)) for j in x] for x in u]


def intervalize_samples(u):
	return [[(np.min(j),np.max(j)) for j in x] for x in u]

#computes the TVB only for the final timestep
def total_variation_bound(u_final):
	result = []
	
	for i in range(0, len(u_final)-1, 1):
		result.append(abs(u_final[i] - u_final[i + 1]))	
	return sum(result)

def total_variation_bound_samples(u_final):
	result = []
	for i in range(0, len(u_final)-1, 1):
		result.append(u_final[i] - u_final[i + 1])

	abs_result = [abs(x) for x in result]
	summed = sum(abs_result)
	return Interval(np.min(summed),np.max(summed))

def get_xrange(u0,dx):
	return [float(i)*dx for i in range(len(u0))]



def plot_(us,naive,samples,xrange_,timesteps,title,savepath,same_scale = False,just_us=False):
	plt.rcParams['axes.axisbelow'] = True
	S = 35#120
	FS = 17
	mark_wid = .475

	fl = 0
	if fl:
		S = 80#120
		mark_wid = .5	
		lmarkr =  MarkerStyle(r"$|\!)$")
		lmarkr._transform.rotate_deg(270)
		umarkr =  MarkerStyle(r"$|\!)$")
		umarkr._transform.rotate_deg(90)
	else:
		mark_wid = .6
		S = 58
		lmarkr = MarkerStyle('o', fillstyle='bottom')
		umarkr = MarkerStyle('o', fillstyle='top')
	

	if just_us == True:
		naive = None
	
	figure, axis = plt.subplots(2, 2,figsize=(10, 10))
	fst_ts = int(np.floor(0.333*timesteps))
	snd_ts = int(np.floor(0.666*timesteps))

	total_min = np.inf
	total_max = -np.inf

	if naive==None:
		pass
	else:
		naive_infs0 = [i[0] for i in naive[0]]
		naive_sups0 = [i[1] for i in naive[0]]

		naive_infs_2nd = [i[0] for i in naive[int(np.floor(timesteps*0.333))]]
		naive_sups_2nd = [i[1] for i in naive[int(np.floor(timesteps*0.333))]]

		naive_infs_3rd = [i[0] for i in naive[int(np.floor(timesteps*0.66))]]
		naive_sups_3rd = [i[1] for i in naive[int(np.floor(timesteps*0.66))]]

		naive_infs_last = [i[0] for i in naive[-1]]
		naive_sups_last = [i[1] for i in naive[-1]]


		naive_min = min(min(naive_infs0),min(naive_infs_2nd),min(naive_infs_3rd),min(naive_infs_last))
		naive_max = max(max(naive_sups0),max(naive_sups_2nd),max(naive_sups_3rd),max(naive_sups_last))
		total_min = min(total_min,naive_min)
		total_max = max(total_max,naive_max)

		axis[0, 0].scatter(xrange_, naive_infs0, marker=lmarkr,label='naive bounds',color="red",s=S,linewidth=mark_wid)
		axis[0, 0].scatter(xrange_, naive_sups0, marker=umarkr,color="red",s=S,linewidth=mark_wid)


		axis[0, 1].scatter(xrange_, naive_infs_2nd,marker=lmarkr, label='naive bounds',color="red",s=S,linewidth=mark_wid)
		axis[0, 1].scatter(xrange_, naive_sups_2nd,marker=umarkr, color="red",s=S,linewidth=mark_wid)


		axis[1, 0].scatter(xrange_, naive_infs_3rd, marker=lmarkr,label='naive bounds',color="red",s=S,linewidth=mark_wid)
		axis[1, 0].scatter(xrange_, naive_sups_3rd, marker=umarkr,color="red",s=S,linewidth=mark_wid)


		axis[1, 1].scatter(xrange_, naive_infs_last, marker=lmarkr,label='naive bounds',color="red",s=S,linewidth=mark_wid)
		axis[1, 1].scatter(xrange_, naive_sups_last, marker=umarkr,color="red",s=S,linewidth=mark_wid)


	if us==None:
		return

	us_infs0 = [i[0] for i in us[0]]
	us_sups0 = [i[1] for i in us[0]]

	us_infs_2nd = [i[0] for i in us[int(np.floor(timesteps*0.333))]]
	us_sups_2nd = [i[1] for i in us[int(np.floor(timesteps*0.333))]]

	us_infs_3rd = [i[0] for i in us[int(np.floor(timesteps*0.66))]]
	us_sups_3rd = [i[1] for i in us[int(np.floor(timesteps*0.66))]]

	us_infs_last = [i[0] for i in us[-1]]
	us_sups_last = [i[1] for i in us[-1]]

	mgridcol = '0.9'
	gridcol = '0.95'
	us_min = min(min(us_infs0),min(us_infs_2nd),min(us_infs_3rd),min(us_infs_last))
	us_max = max(max(us_sups0),max(us_sups_2nd),max(us_sups_3rd),max(us_sups_last))
	total_min = min(total_min,us_min)
	total_max = max(total_max,us_max)


	axis[0, 0].grid(axis='x', color=mgridcol)
	axis[0, 0].grid(axis='y', color=mgridcol)

	axis[0, 0].set_ylabel('Bounds on u(x,t)',fontsize=13)
	axis[0, 0].xaxis.set_minor_locator(AutoMinorLocator(5))
	axis[0, 0].grid(which='minor', color=gridcol, linestyle=':')
	axis[0, 0].scatter(xrange_, us_infs0, label='our bounds',marker=lmarkr, color="blue",s=S,linewidth=mark_wid)
	axis[0, 0].scatter(xrange_, us_sups0, marker=umarkr,color="blue",s=S,linewidth=mark_wid)
	axis[0, 0].set_title(title + " step 0", fontsize=FS)


	axis[0, 1].grid(axis='x', color=mgridcol)
	axis[0, 1].grid(axis='y', color=mgridcol)
	axis[0, 1].xaxis.set_minor_locator(AutoMinorLocator(5))
	axis[0, 1].grid(which='minor', color=gridcol, linestyle=':')
	axis[0, 1].scatter(xrange_, us_infs_2nd, label='our bounds',marker=lmarkr,color="blue",s=S,linewidth=mark_wid)
	axis[0, 1].scatter(xrange_, us_sups_2nd, marker=umarkr, color="blue",s=S,linewidth=mark_wid)
	axis[0, 1].set_title(title + " step " + str(fst_ts), fontsize=FS)


	axis[1, 0].grid(axis='x', color=mgridcol)
	axis[1, 0].grid(axis='y', color=mgridcol)
	axis[1, 0].xaxis.set_minor_locator(AutoMinorLocator(5))
	axis[1, 0].grid(which='minor', color=gridcol, linestyle=':')
	axis[1, 0].set_ylabel('Bounds on u(x,t)',fontsize=13)
	axis[1, 0].set_xlabel('Spatial Dimension (x)',fontsize=13)
	axis[1, 0].scatter(xrange_, us_infs_3rd, marker=lmarkr, label='our bounds',color="blue",s=S,linewidth=mark_wid)
	axis[1, 0].scatter(xrange_, us_sups_3rd, marker=umarkr, color="blue",s=S,linewidth=mark_wid)
	axis[1, 0].set_title(title + " step " + str(snd_ts), fontsize=FS)


	axis[1, 1].grid(axis='x', color=mgridcol)
	axis[1, 1].grid(axis='y', color=mgridcol)
	axis[1, 1].xaxis.set_minor_locator(AutoMinorLocator(5))
	axis[1, 1].grid(which='minor', color=gridcol, linestyle=':')
	axis[1, 1].set_xlabel('Spatial Dimension (x)',fontsize=13)
	axis[1, 1].scatter(xrange_, us_infs_last,marker=lmarkr, label='our bounds',color="blue",s=S,linewidth=mark_wid)
	axis[1, 1].scatter(xrange_, us_sups_last,marker=umarkr, color="blue",s=S,linewidth=mark_wid)
	axis[1, 1].set_title(title + " step " + str(timesteps), fontsize=FS)




	total_min = total_min - 0.275*(abs(total_min)) #do this to add a little extra empty space for displaying low/upper limits
	total_max = total_max + 0.175*(abs(total_max))

	if same_scale:
		axis[0,0].axis(ymin=total_min,ymax=total_max) 
		axis[0,1].axis(ymin=total_min,ymax=total_max)
		axis[1,0].axis(ymin=total_min,ymax=total_max) 
		axis[1,1].axis(ymin=total_min,ymax=total_max) 

	if samples==None:
		raise Exception
	else:
		sample_infs0 = [i[0] for i in samples[0]]
		samples_sups0 = [i[1] for i in samples[0]]

		samples_infs_2nd = [i[0] for i in samples[int(np.floor(timesteps*0.333))]]
		samples_sups_2nd = [i[1] for i in samples[int(np.floor(timesteps*0.333))]]

		samples_infs_3rd = [i[0] for i in samples[int(np.floor(timesteps*0.66))]]
		samples_sups_3rd = [i[1] for i in samples[int(np.floor(timesteps*0.66))]]

		samples_infs_last = [i[0] for i in samples[-1]]
		samples_sups_last = [i[1] for i in samples[-1]]

		axis[0, 0].scatter(xrange_, sample_infs0, marker=lmarkr,label='sampled bounds',color="green",s=S,linewidth=mark_wid)
		axis[0, 0].scatter(xrange_, samples_sups0, marker=umarkr,color="green",s=S,linewidth=mark_wid)


		axis[0, 1].scatter(xrange_, samples_infs_2nd, marker=lmarkr,label='sampled bounds',color="green",s=S,linewidth=mark_wid)
		axis[0, 1].scatter(xrange_, samples_sups_2nd, marker=umarkr,color="green",s=S,linewidth=mark_wid)


		axis[1, 0].scatter(xrange_, samples_infs_3rd, marker=lmarkr,label='sampled bounds',color="green",s=S,linewidth=mark_wid)
		axis[1, 0].scatter(xrange_, samples_sups_3rd, marker=umarkr,color="green",s=S,linewidth=mark_wid)


		axis[1, 1].scatter(xrange_, samples_infs_last, marker=lmarkr,label='sampled bounds',color="green",s=S,linewidth=mark_wid)
		axis[1, 1].scatter(xrange_, samples_sups_last, marker=umarkr,color="green",s=S,linewidth=mark_wid)



	# Add a legend
	#plt.legend()
	axis[0,0].legend(loc='upper right') 

	# Show the plot
	#plt.show()
	plt.savefig(savepath, bbox_inches='tight')


def compute_width_ratios(m1_bounds,m2_bounds):
	result = []
	for i in range(len(m1_bounds)):
		for j in range(len(m1_bounds[i])):

			l_m1,u_m1 = m1_bounds[i][j]
			m1 = u_m1 - l_m1

			l_m2,u_m2 = m2_bounds[i][j]
			m2 = u_m2 - l_m2

			result.append(m1/m2)

	return geo_mean(result)
		

def compute_inclusions(us,naive):
	total = 0
	successes = 0
	for i in range(len(us)):
		for j in range(len(us[i])):
			total = total + 1
			l_us,u_us = us[i][j]
			l_naive,u_naive = naive[i][j]

			if (u_us <= u_naive) and (l_naive <= l_us):
				successes = successes + 1


			

	return (float(successes)/float(total))*100.0



def CFL_check(row,dx,dt,BENCHMARK):


	if BENCHMARK == "burgers":
		return burgers_cfl_check(row,dx,dt)
	elif BENCHMARK == "LWR":
		return LWR_cfl_check(row,dx,dt)
	elif BENCHMARK == "chezy":
		return chezy_cfl_check(row,dx,dt)
	elif BENCHMARK == "trilinear":
		return trilinear_cfl_check(row,dx,dt)
	elif BENCHMARK == "cubic":
		return cubic_cfl_check(row,dx,dt)
	elif BENCHMARK == "main":
		return cubic_cfl_check(row,dx,dt)
	elif BENCHMARK == "buckley_leverett":
		return buckley_leverett_cfl_check(row,dx,dt)
	else:
		print("no benchmark recognized!")
		raise Exception()




def first_CFL_violation(m_bounds,dx,dt,BENCHMARK):
	count = 0
	for i in range(len(m_bounds)-1):
		row = m_bounds[i]
		if not CFL_check(row,dx,dt,BENCHMARK):
			return count
		else:
			count = count + 1

	return "Safe"
