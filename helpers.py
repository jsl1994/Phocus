import mpmath
import numpy as np
from affapy.aa import Affine
from affapy.ia import Interval
from MixedAAIA import *


def cartesian_product(*arrays):
    la = len(arrays)
    dtype = np.result_type(*arrays)
    arr = np.empty([len(a) for a in arrays] + [la], dtype=dtype)
    for i, a in enumerate(np.ix_(*arrays)):
        arr[...,i] = a
    return arr.reshape(-1, la)


#used by Phocus to enumerate over the corners
def get_corners(lx1,ux1,lx2,ux2,lx3,ux3):
	x1s = np.linspace(lx1,ux1,2)
	x2s = np.linspace(lx2,ux2,2)
	x3s = np.linspace(lx3,ux3,2)
	xys = np.asarray(cartesian_product(x1s,x2s,x3s))
	return xys

#used by Phocus to enumerate over the corners
def get_corners4(lx1,ux1,lx2,ux2,lx3,ux3,lx4,ux4):
	x1s = np.linspace(lx1,ux1,2)
	x2s = np.linspace(lx2,ux2,2)
	x3s = np.linspace(lx3,ux3,2)
	x4s = np.linspace(lx4,ux4,2)
	xys = np.asarray(cartesian_product(x1s,x2s,x3s,x4s))
	return xys

#Naive zonotope abstract transformer from DeepZ [Singh et al. Neurips 2018]
def ReluDeepZ(self):
	lx, ux = float(self.interval.inf), float(self.interval.sup)

	if lx > 0:
		return self

	if ux < 0:
		return Affine([0,0])

	if lx == ux:
		return Affine([max(0,lx), max(0,lx)])

	lambda_opt = ux/(ux-lx)

	mu1 = -(ux*lx)/(2*(ux-lx))

	mu2 = mu1

	alpha = mpmath.mpmathify(lambda_opt)
	dzeta = mpmath.mpmathify(mu1)
	delta = mpmath.mpmathify(mu2)

	return self._affineConstructor(alpha, dzeta, delta)

#Naive zonotope abstract transformer from DeepZ [Singh et al. Neurips 2018]
def ReluDeepZ_mixed(self):
	lx, ux = float(self.bounds.inf), float(self.bounds.sup)

	if lx > 0:  
		return self

	if ux < 0:
		new_affine_form = Affine([0,0]) 
		new_bounds = Interval(0,0)
		return MixedAffine(new_affine_form,new_bounds)

	if lx == ux:
		new_affine_form = Affine([max(0,lx),max(0,lx)]) 
		new_bounds = Interval(max(0,lx),max(0,lx))
		return MixedAffine(new_affine_form,new_bounds)

	lambda_opt = ux/(ux-lx)

	mu1 = -(ux*lx)/(2*(ux-lx))

	mu2 = mu1

	alpha = mpmath.mpmathify(lambda_opt)
	dzeta = mpmath.mpmathify(mu1)
	delta = mpmath.mpmathify(mu2)

	res = (alpha*self.affine_form)+dzeta
	res = AddNewNoiseSymbol(res,delta)
	refined_interval = Interval(max(0,lx),max(0,ux))

	return MixedAffine(res,refined_interval)


def Log_mixed(x):
	assert(type(x) is MixedAffine)
	lx, ux = float(self.bounds.inf), float(self.bounds.sup)
	ly = np.log(lx)
	uy = np.log(ux)
	new_bounds = Interval(ly,uy)
	y = x.affine_form.log()
	return MixedAffine(y,new_bounds)


def Sqrt_mixed(x):
	assert(type(x) is MixedAffine)
	lx, ux = float(self.bounds.inf), float(self.bounds.sup)
	ly = np.sqrt(lx)
	uy = np.sqrt(ux)
	new_bounds = Interval(ly,uy)
	y = x.affine_form.sqrt()
	return MixedAffine(y,new_bounds)

#overload that selects which version of the Relu function to call depending on the type of x
def Relu(x):
	if type(x) in [float, int, np.float64]:
		return max(0,x)

	elif type(x) is MixedAffine:
		return ReluDeepZ_mixed(x)

	elif type(x) is Affine:
		return ReluDeepZ(x)

#overload that selects which version of the Log function to call depending on the type of x
def Logarithm(x):
	if type(x) in [float, int, np.float64]:
		return np.log(x)
	elif type(x) is MixedAffine:
		return Log_mixed(x)


#overload that selects which version of the Sqrt function to call depending on the type of x
def SquareRt(x):
	if type(x) in [float, int, np.float64]:
		return np.sqrt(x)
	elif type(x) is MixedAffine:
		return Sqrt_mixed(x)
	elif type(x) is Affine:
		return x.sqrt()

#used to manage side effects since the zonotope abstract domain maintains a global noise symbol count variable
def get_zonos_count():
	return Affine._weightCount

#used to manage side effects since the zonotope abstract domain maintains a global noise symbol count variable
def reset_zonos(count_):
	Affine._weightCount = count_

#used to manage side effects since the zonotope abstract domain maintains a global noise symbol count variable
def clear_zonos():
	Affine._weightCount = 1

def return_range(u0):
	return (u0.bounds.sup-u0.bounds.inf)*0.5

def get_init_val(f,xs,eps):
	vs = [f(x) for x in xs]
	res = [getMixedAffine(v-eps,v+eps) for v in vs]
	return res

#this function is deliberately designed to make a "try" subroutine fail so as to not be executed. It exists solely for debugging purposes
def fail():
	return 1./0.

#simple (numerically stable) function to compute the geometric mean of a list
def geo_mean(iterable):
    return np.exp(np.log(iterable).mean())

def scalarize_init_conds(u0):
	return [x.sample_() for x in u0] 

#used as a pretty printer for strings
def str_(num_,r=2):
	if type(num_) is str:
		return num_
	return str(round(num_,r))

def str_pt(num):
	s = str(num)
	s = s.replace('.','pt')
	return s


def list_augment(lst,eps=0.01):
	assert(type(lst) is list)
	neg = [x-eps for x in lst]
	add = [x+eps for x in lst]
	return lst+neg+add
