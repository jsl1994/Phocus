import mpmath
import numpy as np
from affapy.aa import Affine
from scipy.stats import norm
import math
from helpers import *

#convex flux for the Burgers PDE
def burgers_flux(x):
	return 0.5*x*x

def burgers_flux_np_vectorized(x):
	return 0.5*np.multiply(x,x)

def bugers_flux_deriv(x):
	return x

#input is scalar
def burgers_flux_deriv_inv(x):
	return [x]

burgers_package = [burgers_flux,burgers_flux_np_vectorized,burgers_flux_deriv_inv,"burgers"]


#from Applied Partial Differential Equations textbook problem 21 (pg 28)
#this flux models the flood height of the travelling wave
def chezy_flux(x):
	return SquareRt(x)*x

def chezy_flux_np_vectorized(x):
	#print(x)
	return np.multiply(np.sqrt(x),x)

def chezy_flux_deriv(x):
	return 1.5*SquareRt(x)

#input is scalar
def chezy_flux_deriv_inv(x):
	return [((2./3.)*x)*((2./3.)*x)] 

chezy_package = [chezy_flux,chezy_flux_np_vectorized,chezy_flux_deriv_inv,"chezy"]




def LWR_flux(x):
	return x*(-x+1)

def LWR_flux_np_vectorized(x):
	return np.multiply(x,-x+1)


def LWR_flux_deriv(x):
	return -2*x+1

#input is scalar
def LWR_flux_deriv_inv(x):
	return [(-0.5*x)+(0.5)] #inverse of a linear function


LWR_package = [LWR_flux,LWR_flux_np_vectorized,LWR_flux_deriv_inv,"LWR"]

def log_flux(x):
	return Logarithm(x)

def log_flux_np_vectorized(x):
	return np.log(x)

#input is scalar
def log_flux_deriv_inv(x):
	return [1./x]


log_flux_package = [log_flux,log_flux_np_vectorized,log_flux_deriv_inv,"log"]

def trilinear_flux(x):
	return -Relu(-x)+Relu(x-1)


def trilinear_flux_np_vectorized(x):
	#return -Relu(-x)+Relu(x-1)
	return -np.maximum(-x,0) + np.maximum(x-1.0,0)

def trilinear_deriv(x):
	return 1

#input is scalar
def trilinear_deriv_inv(x):
	#only need to return the breakpoints
	return [0.0,1.0]


trilinear_flux_package = [trilinear_flux,trilinear_flux_np_vectorized,trilinear_deriv_inv,"trilinear"]


#input is scalar OR interval
def cubic_flux(x):
	return x*x*x

def cubic_flux_np_vectorized(x):
	return np.multiply(np.multiply(x,x),x)

#input is scalar
def cubic_deriv_inv(x):
	if x < 0:
		return []
	return [-np.sqrt(x/3.0),np.sqrt(x/3.0)]

cubic_flux_package = [cubic_flux,cubic_flux_np_vectorized,cubic_deriv_inv,"cubic"]


#input is scalar OR interval
def buckley_leverett_flux(x):
	sq = x*x
	return sq/(sq+(0.25*(1-x)*(1-x)))

def buckley_leverett_flux_np_vectorized(x):
	sq = np.multiply(x,x)
	prod2 = np.multiply(-x+1,-x+1)*0.25
	denom = sq+prod2
	return np.divide(sq,denom)


#input is scalar
def buckleyleverett_deriv_inverse(y):
	#denom
	#u^4 - 0.8 u^3 + 0.56 u^2 - 0.16 u + 0.04
	denom_coefs = [1,-0.8,.56,-0.16,0.04]
	denom_coefs_scaled  = [x*y for x in denom_coefs]

	num_coefs = [0,0,-0.32,0.32,0]
	num_coefs_neg = [-x for x in num_coefs]

	coeffs = [sum(x) for x in zip(denom_coefs_scaled, num_coefs_neg)]

	rts = list(np.roots(coeffs))
	rts_ = [float(np.real_if_close(x)) for x in rts if x.imag==0.]
#	rts_ = [float(x.real) for x in rts if abs(x.imag)<0.1]

	return rts_

buckleyleverett_flux_package = [buckley_leverett_flux,buckley_leverett_flux_np_vectorized,buckleyleverett_deriv_inverse,"buckley_leverett"]

#####################################################################################################
#
# The following are only for CIR/Upwinding which is non-conservative and thus uses f'(x) instead of f(x) 	
#
#####################################################################################################
def burgers_prime_flux(x):
	return x

def burgers_prime_flux_np_vectorized(x):
	return x

#input is scalar
def burgers_prime_flux_deriv_inv(x):
	return []	#2nd deriv is constant 1

burgers_prime_package = [burgers_prime_flux,burgers_prime_flux_np_vectorized,burgers_prime_flux_deriv_inv,"burgers"]



def LWR_prime_flux(x):
	return -2*x+1

def LWR_prime_flux_np_vectorized(x):
	return -2*x+1

#input is scalar
def LWR_prime_flux_deriv_inv(x):
	return []	#2nd deriv is nonzero constant 

LWR_prime_package = [LWR_prime_flux,LWR_prime_flux_np_vectorized,LWR_prime_flux_deriv_inv,"LWR"]


def cubic_prime_flux(x):
	return (x*x*3)

def cubic_prime_flux_np_vectorized(x):
	return np.multiply(x,x)*3

#input is scalar
def cubic_prime_flux_deriv_inv(x):
	return [x/6.0]


cubic_prime_package = [cubic_prime_flux,cubic_prime_flux_np_vectorized,cubic_prime_flux_deriv_inv,"cubic"]

def log_prime_flux(x):
	return 1./x

def log_prime_flux_np_vectorized(x):
	return np.divide(1.,x)

def log_prime_flux_deriv_inv(x):
	if x>0:
		return []
	elif x==0:
		raise Exception
	else:
		return [-np.sqrt(-1./x),np.sqrt(-1./x)]	

log_prime_package = [log_prime_flux,log_prime_flux_np_vectorized,log_prime_flux_deriv_inv,"log"]


def chezy_prime_flux(x):
	return SquareRt(x)*1.5

def chezy_prime_flux_np_vectorized(x):
	return np.multiply(np.sqrt(x),1.5)

#input is scalar
def chezy_prime_flux_deriv_inv(x):
	return [(9./16.)/(x*x)]	#2nd deriv is constant 1

chezy_prime_package = [chezy_prime_flux,chezy_prime_flux_np_vectorized,chezy_prime_flux_deriv_inv,"chezy"]

