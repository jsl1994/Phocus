#general template
import mpmath
import numpy as np
from affapy.aa import Affine
from sklearn.linear_model import LinearRegression
from scipy.stats import norm
import math
from MixedAAIA import *
from helpers import *
from fluxes import *


##############################################################################################
#
# LEAPFROG (2ND ORDER, NON-MONOTONIC)
#
##############################################################################################

#leapfrog stencil: x_n^{i+1} = x_n^{i-1} - c*(f(x_{n+1}^{i}) - f(x_{n-1}^{i}))
def leapfrog_np_vectorized(x1,x2,x3,f,c):
	return np.add(x1, -np.multiply(c,(f(x2)-f(x3))))

#leapfrog: x_n^{i+1} = x_n^{i-1} - c*(f(x_{n+1}^{i}) - f(x_{n-1}^{i}))
def leapfrog_scalar(x1,x2,x3,f,c):
	return x1 - c * (f(x2)-f(x3))


def leapfrog_optimal_interval(x1,x2,x3,f,df_inv,c):
	crit_pts = df_inv(0)

	#get bounds
	lx1, ux1 = float(x1.inf), float(x1.sup)
	lx2, ux2 = float(x2.inf), float(x2.sup)
	lx3, ux3 = float(x3.inf), float(x3.sup)

	#filters all critical points that are within the interval range
	x2_crit_pts = [x2 for x2 in crit_pts if x2 <= ux2 and x2>=lx2] + [lx2,ux2]
	x3_crit_pts = [x3 for x3 in crit_pts if x3 <= ux3 and x3>=lx3] + [lx3,ux3]

	#optimize over each variable independently
	x2_min = min([-c*f(x2) for x2 in x2_crit_pts])
	x2_max = max([-c*f(x2) for x2 in x2_crit_pts])

	x3_min = min([c*f(x3) for x3 in x3_crit_pts])
	x3_max = max([c*f(x3) for x3 in x3_crit_pts])

	l = lx1 + x2_min + x3_min
	u = ux1 + x2_max + x3_max
	return Interval(l,u)

def leapfrog_synthesized_zono(x1,x2,x3,f,df_inv,c,N=10):

	#get grid points
	lx1, ux1 = float(x1.bounds.inf), float(x1.bounds.sup)
	x1s = np.linspace(lx1,ux1,N)

	lx2, ux2 = float(x2.bounds.inf), float(x2.bounds.sup)
	x2s = np.linspace(lx2,ux2,N)

	lx3, ux3 = float(x3.bounds.inf), float(x3.bounds.sup)
	x3s = np.linspace(lx3,ux3,N)

	xys = np.asarray(cartesian_product(x1s,x2s,x3s))

	zs = [leapfrog_scalar(a[0],a[1],a[2],f,c) for a in xys]
	zs = np.asarray(zs)

	reg = LinearRegression().fit(xys, zs) #synthesize the affine form coefficients using linear regression

	A1,A2,A3 = reg.coef_
	C1 = reg.intercept_

	#need to solve
	#max|(x1 - c (f(x2)-f(x3))) - (A1*x1 + A2*x2 + A3*x3 + C1)|
	x2_crit_pts = df_inv(A2/(-c))
	x3_crit_pts = df_inv(A3/(c))
	#filters all critical points that are within the interval range
	x2_crit_pts = [x2_ for x2_ in x2_crit_pts if x2_ <= ux2 and x2_>=lx2] + [lx2,ux2]
	x3_crit_pts = [x3_ for x3_ in x3_crit_pts if x3_ <= ux3 and x3_>=lx3] + [lx3,ux3]	


	#case 1: maximize (x1 - c (f(x2)-f(x3))) - (A1*x1 + A2*x2 + A3*x3 + C1)
	x1_case1_max  = max((1-A1)*lx1,(1-A1)*ux1)
	x2_case1_max = max([-c*f(x2_)-(A2*x2_) for x2_ in x2_crit_pts])	#optimize over each variable individually since objective is additively separable
	x3_case1_max = max([c*f(x3_)-(A3*x3_) for x3_ in x3_crit_pts])
	m_case1 = x1_case1_max + x2_case1_max + x3_case1_max-C1

	#case 2: maximize (A1*x1 + A2*x2 + A3*x3 + C1) - (x1 - c (f(x2)-f(x3)))
	x1_case2_max  = max((-1+A1)*lx1,(-1+A1)*ux1)
	x2_case2_max = max([c*f(x2_)+(A2*x2_) for x2_ in x2_crit_pts])
	x3_case2_max = max([-c*f(x3_)+(A3*x3_) for x3_ in x3_crit_pts])
	m_case2 = x1_case2_max + x2_case2_max + x3_case2_max+C1

	max_diff = max(m_case1,m_case2)

	res = (A1*x1.affine_form)+(A2*x2.affine_form)+(A3*x3.affine_form)+C1
	res = AddNewNoiseSymbol(res,max_diff)

	refined_interval = leapfrog_optimal_interval(x1.bounds,x2.bounds,x3.bounds,f,df_inv,c)
	return MixedAffine(res,refined_interval)


#use the interval lifting of f and interval addition
def leapfrog_naive_zono(x1,x2,x3,f,c):
	res = leapfrog_scalar(x1,x2,x3,f,c)
	return res

##############################################################################################
#
# LAX-FRIEDRICHS (MONOTONIC, CONSERVATIVE)
#
##############################################################################################

#lax_friedrichs: x_n^{i+1} = 0.5*(x_{n+1}^{i}+x_{n-1}^i) - c*(f(x_{n+1}^{i}) - f(x_{n-1}^{i}))
def lax_friedrichs_scalar(x1,x2,f,c):
	return (0.5*(x1+x2)) - (c * (f(x1)-f(x2)))

def lax_friedrichs_np_vectorized(x1,x2,f,c): #used for the sampled points baseline since we can process thousands of points in parallel
	t1 = np.multiply(np.add(x1,x2),0.5) 
	t2 = np.multiply(np.add(f(x1),-f(x2)),-c) #all arithmetic operations use numpy vectorized operations
	return np.add(t1,t2)


def lax_friedrichs_optimal_interval(x1,x2,f,df_inv,c):
	x1_crit_pts = df_inv(.5/c)
	x2_crit_pts = df_inv(.5/(-c))

	#get bounds
	lx1, ux1 = float(x1.inf), float(x1.sup)
	lx2, ux2 = float(x2.inf), float(x2.sup)

	#filters all critical points that are within the interval range
	x1_crit_pts = [x1_ for x1_ in x1_crit_pts if x1_ <= ux1 and x1_>=lx1] + [lx1,ux1]
	x2_crit_pts = [x2_ for x2_ in x2_crit_pts if x2_ <= ux2 and x2_>=lx2] + [lx2,ux2]

	#optimize over each variable independently
	x1_min = min([(0.5*x1_)-(c*f(x1_)) for x1_ in x1_crit_pts])
	x1_max = max([(0.5*x1_)-(c*f(x1_)) for x1_ in x1_crit_pts])

	x2_min = min([(0.5*x2_)+(c*f(x2_)) for x2_ in x2_crit_pts])
	x2_max = max([(0.5*x2_)+(c*f(x2_)) for x2_ in x2_crit_pts])

	l = x1_min + x2_min
	u = x1_max + x2_max
	return Interval(l,u)


def lax_friedrichs_synthesized_zono(x1,x2,f,df_inv,c,N=10):
	#x1,x2 = liftToMixedAffine(x1,x2)
	#get grid points
	lx1, ux1 = float(x1.bounds.inf), float(x1.bounds.sup)
	x1s = np.linspace(lx1,ux1,N)

	lx2, ux2 = float(x2.bounds.inf), float(x2.bounds.sup)
	x2s = np.linspace(lx2,ux2,N)

	xys = np.asarray(cartesian_product(x1s,x2s))

	zs = [lax_friedrichs_scalar(a[0],a[1],f,c) for a in xys]
	zs = np.asarray(zs)

	reg = LinearRegression().fit(xys, zs) #synthesize the affine form coefficients using linear regression

	A1,A2 = reg.coef_ #the synthesized linear bound coefficients
	C1 = reg.intercept_
	#print("A ",A1)
	#print("B ",A2)
	#print("C ",C1)

	#need to solve the following optimization problem to ensure soundness
	# max|0.5*(x1+x2) - c (f(x1)-f(x2))) - (A1*x1 + A2*x2 + C1)|
	x1_crit_pts = df_inv((0.5-A1)/c)
	x2_crit_pts = df_inv((0.5-A2)/(-c))

	#x1_crit_pts = list_augment(x1_crit_pts)  #This is only for debugging
	#x2_crit_pts = list_augment(x2_crit_pts)

	#filters all critical points that are within the interval range
	x1_crit_pts = [x1_ for x1_ in x1_crit_pts if x1_ <= ux1 and x1_>=lx1] + [lx1,ux1]	
	x2_crit_pts = [x2_ for x2_ in x2_crit_pts if x2_ <= ux2 and x2_>=lx2] + [lx2,ux2]

	#case 1: maximize (0.5*(x1+x2) - c (f(x1)-f(x2)))) - (A1*x1 + A2*x2 + C1)
	x1_case1_max = max([(0.5*x1_)-(c*f(x1_))-(A1*x1_) for x1_ in x1_crit_pts])
	x2_case1_max = max([(0.5*x2_)+(c*f(x2_))-(A2*x2_) for x2_ in x2_crit_pts])	#optimize over each variable individually since the objective is separable
	m_case1 = x1_case1_max + x2_case1_max - C1

	#case 2: maximize  (A1*x1 + A2*x2 + C1) - (0.5*(x1+x2) - c (f(x1)-f(x2))))
	x1_case2_max = max([-((0.5*x1_)-(c*f(x1_))-(A1*x1_)) for x1_ in x1_crit_pts])
	x2_case2_max = max([-((0.5*x2_)+(c*f(x2_))-(A2*x2_)) for x2_ in x2_crit_pts])	#optimize over each variable individually since the objective is separable
	m_case2 = x1_case2_max + x2_case2_max + C1

	max_diff = max(m_case1,m_case2)
	#print("D ",max_diff)

	res = (A1*x1.affine_form)+(A2*x2.affine_form)+C1
	res = AddNewNoiseSymbol(res,max_diff)

	refined_interval = lax_friedrichs_optimal_interval(x1.bounds,x2.bounds,f,df_inv,c)
	return MixedAffine(res,refined_interval)

#should use the interval lifting of f and interval addition
def lax_friedrichs_naive_zono(x1,x2,f,c,N=10):
	return lax_friedrichs_scalar(x1,x2,f,c)



##############################################################################################
#
# COURANT-ISAACSON-REES (NONLINEAR, NONCONSERVATIVE)
#
##############################################################################################

def univariate_flux_opt_interval(x1,f,df_inv):
	x1_crit_pts = df_inv(0)
	lx1, ux1 = float(x1.bounds.inf), float(x1.bounds.sup)
	#filters all critical points that are within the interval range

	x1_crit_pts = [x1 for x1 in x1_crit_pts if x1 <= ux1 and x1>=lx1] + [lx1,ux1]

	x1_min = min([f(x1) for x1 in x1_crit_pts])
	x1_max = max([f(x1) for x1 in x1_crit_pts])

	return Interval(x1_min,x1_max)


def univariate_flux_synthesis(x1,f,df_inv,N=10):
	if f == burgers_prime_flux:
		return x1

	lx1, ux1 = float(x1.bounds.inf), float(x1.bounds.sup)
	x1s = np.linspace(lx1,ux1,N)
	x1s = x1s.reshape(-1,1)#x1s.reshape((len(x1s), 1))

	zs = [f(a) for a in x1s]
	zs = np.asarray(zs)

	reg = LinearRegression().fit(x1s, zs)

	
	A1 = reg.coef_[0][0]
	C1 = reg.intercept_[0]
	

	x1_crit_pts = df_inv(A1)
	x1_crit_pts = [x1 for x1 in x1_crit_pts if x1 <= ux1 and x1>=lx1] + [lx1,ux1]	

	#case 1: maximize f(x1) - (A1*x1 + C1)
	x1_case1_max = max([f(x1)-(A1*x1) for x1 in x1_crit_pts])
	m_case1 = x1_case1_max - C1

	#case 2: maximize (A1*x1 + C1) - f(x1)
	x1_case2_max = max([-(f(x1)-(A1*x1)) for x1 in x1_crit_pts])
	m_case2 = x1_case2_max + C1

	max_diff = max(m_case1,m_case2)
	
	res = (A1*x1.affine_form)+C1
	res = AddNewNoiseSymbol(res,max_diff)

	refined_interval = univariate_flux_opt_interval(x1,f,df_inv)
	return MixedAffine(res,refined_interval)


def CIR_scalar(x1,x2,x3,fp,c):
	return x1 - c*((Relu(fp(x1))*(x1-x2)) + (-Relu(-fp(x1))*(x3-x1)))

def CIR_scalar4(x1,x2,x3,x4,c=1):
	return x1 - ((c*Relu(x2)*(x1-x3))-(c*Relu(-x2)*(x4-x1)))


def CIR_np_vectorized(x1,x2,x3,fp,c=1):
	return x1 - (((np.multiply(np.maximum(0,fp(x1)),(x1-x2))-np.multiply(np.maximum(0,-fp(x1)),(x3-x1))))*c)


def CIR_optimal_interval_4(x1,x2,x3,x4,c):

	lx1, ux1 = float(x1.inf), float(x1.sup)
	lx2, ux2 = float(x2.inf), float(x2.sup)
	lx3, ux3 = float(x3.inf), float(x3.sup)
	lx4, ux4 = float(x4.inf), float(x4.sup)

	if ux2 >= 0 and lx2 <= 0:
		tb = Interval(0,ux2)*(c*(Interval(lx1,ux1)-Interval(lx3,ux3)))
		fb = (-Interval(0,-lx2))*(c*(Interval(lx4,ux4)-Interval(lx1,ux1)))
		l_ = min(tb.inf,fb.inf)
		u_ = max(tb.sup,fb.sup)
		joined = Interval(l_,u_)
		res=Interval(lx1,ux1) - joined
#		res=Interval(lx1,ux1) - (Interval(0,ux2)*(Interval(lx1,ux1)-Interval(lx3,ux3))) + (-Interval(0,-lx2)*(Interval(lx4,ux4)-Interval(lx1,ux1))) #this is equivalent to the above line
		return res

	elif lx2 > 0:
		res=Interval(lx1,ux1) - c*(Interval(lx2,ux2)*(Interval(lx1,ux1)-Interval(lx3,ux3)))
		return res

	elif ux2 < 0:
		res=Interval(lx1,ux1) - c*(-Interval(-ux2,-lx2)*(Interval(lx4,ux4)-Interval(lx1,ux1)))
		return res



def CIR_synthesized_zono(x1,x3,x4,f,df_inv,c,N=10):
	#x1,x3,x4 = liftToMixedAffine(x1,x3,x4)
	x2 = univariate_flux_synthesis(x1,f,df_inv,N)

	#everything below this is from the original implementation
	lx1, ux1 = float(x1.bounds.inf), float(x1.bounds.sup)
	x1s = np.linspace(lx1,ux1,N)

	lx2, ux2 = float(x2.bounds.inf), float(x2.bounds.sup)
	x2s = np.linspace(lx2,ux2,N)

	lx3, ux3 = float(x3.bounds.inf), float(x3.bounds.sup)
	x3s = np.linspace(lx3,ux3,N)

	lx4, ux4 = float(x4.bounds.inf), float(x4.bounds.sup)
	x4s = np.linspace(lx4,ux4,N)

	xys = np.asarray(cartesian_product(x1s,x2s,x3s,x4s))

	zs = [CIR_scalar4(a[0],a[1],a[2],a[3],c) for a in xys]
	zs = np.asarray(zs)

	reg = LinearRegression().fit(xys, zs) #synthesize the affine form coefficients using linear regression

	A1,A2,A3,A4 = reg.coef_ 
	C1 = reg.intercept_

	if ux2 >= 0 and lx2 <= 0:
		corners_pos = get_corners4(lx1,ux1,0,ux2,lx3,ux3,lx4,ux4)
		corners_neg = get_corners4(lx1,ux1,lx2,0,lx3,ux3,lx4,ux4)

		ground_truth_pos = np.asarray([CIR_scalar4(a[0],a[1],a[2],a[3],c) for a in corners_pos])
		evaluation_pos = np.asarray([((A1*a[0])+(A2*a[1])+(A3*a[2])+(A4*a[3])+C1) for a in corners_pos])
#		max_diff_pos = max(abs(ground_truth_pos-evaluation_pos))
		max_diff_pos = max(max(ground_truth_pos-evaluation_pos),max(evaluation_pos-ground_truth_pos))

		ground_truth_neg = np.asarray([CIR_scalar4(a[0],a[1],a[2],a[3],c) for a in corners_neg])
		evaluation_neg = np.asarray([((A1*a[0])+(A2*a[1])+(A3*a[2])+(A4*a[3])+C1) for a in corners_neg])
#		max_diff_neg = max(abs(ground_truth_neg-evaluation_neg))
		max_diff_neg = max(max(ground_truth_neg-evaluation_neg),max(evaluation_neg-ground_truth_neg))

		max_diff = max(max_diff_pos,max_diff_neg)
	
	else:
		corners = get_corners4(lx1,ux1,lx2,ux2,lx3,ux3,lx4,ux4)
		ground_truth = np.asarray([CIR_scalar4(a[0],a[1],a[2],a[3],c) for a in corners])
		evaluation = np.asarray([((A1*a[0])+(A2*a[1])+(A3*a[2])+(A4*a[3])+C1) for a in corners])
		max_diff = max(abs(ground_truth-evaluation))


	res = (A1*x1.affine_form)+(A2*x2.affine_form)+(A3*x3.affine_form)+(A4*x4.affine_form)+C1
	res = AddNewNoiseSymbol(res,max_diff)
	#print("affine form concretized ",res.interval)
	

	refined_interval = CIR_optimal_interval_4(x1.bounds,x2.bounds,x3.bounds,x4.bounds,c)

	return MixedAffine(res,refined_interval)
	

def CIR_naive_zono(x1,x3,x4,fp,c):
	return CIR_scalar(x1,x3,x4,fp,c)



def partial_evaluator_lax_friedrichs(package): 
	flux = package #package specifies the flux
	lax_friedrichs_synth = lambda x1,x2,c : lax_friedrichs_synthesized_zono(x1,x2,flux[0],flux[2],c)
	lax_friedrichs_naive = lambda x1,x2,c : lax_friedrichs_naive_zono(x1,x2,flux[0],c)
	lax_friedrichs_samples = lambda x1_samples,x2_samples,c : lax_friedrichs_np_vectorized(x1_samples,x2_samples,flux[1],c)
	return (lax_friedrichs_synth,lax_friedrichs_naive,lax_friedrichs_samples)


def partial_evaluator_leapfrog(package):
	flux = package #package specifies the flux
	leapfrog_synth = lambda x1,x2,x3,c : leapfrog_synthesized_zono(x1,x2,x3,flux[0],flux[2],c)
	leapfrog_synth.step0 = lambda x1,x2,c : lax_friedrichs_synthesized_zono(x1,x2,flux[0],flux[2],c) #add this tag for the first time step

	leapfrog_naive = lambda x1,x2,x3,c : leapfrog_naive_zono(x1,x2,x3,flux[0],c)
	leapfrog_naive.step0 = lambda x1,x2,c : lax_friedrichs_naive_zono(x1,x2,flux[0],c)

	leapfrog_samples = lambda x1_samples,x2_samples,x3_samples,c : leapfrog_np_vectorized(x1_samples,x2_samples,x3_samples,flux[1],c)
	leapfrog_samples.step0 = lambda x1_samples,x2_samples,c : lax_friedrichs_np_vectorized(x1_samples,x2_samples,flux[1],c)
	return (leapfrog_synth,leapfrog_naive,leapfrog_samples)


def partial_evaluator_CIR(package): 
	flux = package #package specifies the flux
	CIR_synth = lambda x1,x3,x4,c : CIR_synthesized_zono(x1,x3,x4,flux[0],flux[2],c)
	CIR_naive = lambda x1,x3,x4,c : CIR_naive_zono(x1,x3,x4,flux[0],c)
	CIR_samples = lambda x1_samples,x3_samples,x4_samples,c : CIR_np_vectorized(x1_samples,x3_samples,x4_samples,flux[1],c)
	return (CIR_synth,CIR_naive,CIR_samples)





