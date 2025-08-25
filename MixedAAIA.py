from affapy.ia import Interval
from affapy.aa import Affine
import numpy as np


def interval_intersection(a, b):				#intersects two intervals together
    return Interval(max(a.inf, b.inf), min(a.sup, b.sup))

def AddNewNoiseSymbol(self,d): #adds a new noise symbol which is done for nonlinear operations
	return self._affineConstructor(1.,0., d) #updates the affine form object

#This class encodes the combined zonotope-interval abstract domain and was used in my previous paper (Laurel et al. OOPSLA '23)
class MixedAffine: 

    def __init__(self, affine_form_, interval_=None):
        self.affine_form = affine_form_				#the abstract domain maintains an affine form (the zonotope part)
        if interval_ is None:
            self.bounds = self.affine_form.interval		#the abstract domain also maintains an interval (the interval part)
        else:
            # intersect the affine_form's interval with interval_
            self.bounds = interval_intersection(interval_, self.affine_form.interval)	#we can do the reduced product of the zonotope and interval to refine the bounds

    def get_bounds(self):
        return (self.bounds.inf, self.bounds.sup)

    def __add__(self, other):					#implements the standard abstract transformer for addition
        if type(other) is MixedAffine:
            new_affine_form = self.affine_form + other.affine_form
            new_bounds = self.bounds + other.bounds
            return MixedAffine(new_affine_form, new_bounds)

        elif type(other) in [float, int, np.float64]:
            new_affine_form = self.affine_form + other
            new_bounds = self.bounds + other
            return MixedAffine(new_affine_form, new_bounds)
        else:
            raise Exception

    __radd__ = __add__

    def __sub__(self, other):					#implements the standard abstract transformer for subtraction
        if type(other) is MixedAffine:
            new_affine_form = self.affine_form - other.affine_form
            new_bounds = self.bounds - other.bounds
            return MixedAffine(new_affine_form, new_bounds)

        elif type(other) in [float, int, np.float64]:
            new_affine_form = self.affine_form - other
            new_bounds = self.bounds - other
            return MixedAffine(new_affine_form, new_bounds)

        else:
            raise Exception

    def __rsub__(self, other):
        return -self + other

    def __mul__(self, other):					#implements the standard abstract transformer for multiplication
        if type(other) is MixedAffine:
            new_affine_form = self.affine_form * other.affine_form
            new_bounds = self.bounds * other.bounds
            return MixedAffine(new_affine_form, new_bounds)

        elif type(other) in [float, int, np.float64]:
            new_affine_form = self.affine_form * other
            new_bounds = self.bounds * other
            return MixedAffine(new_affine_form, new_bounds)
        else:
            raise Exception

    __rmul__ = __mul__

    def __truediv__(self, other):				#implements the standard abstract transformer for division
        if type(other) is MixedAffine:
            new_affine_form = self.affine_form / other.affine_form
            new_bounds = self.bounds / other.bounds
            return MixedAffine(new_affine_form, new_bounds)

        elif type(other) in [float, int, np.float64]:
            new_affine_form = self.affine_form / other
            new_bounds = self.bounds / other
            return MixedAffine(new_affine_form, new_bounds)
        else:
            raise Exception

    def __rtruediv__(self, other):
        if isinstance(other, self.__class__):
            new_affine_form = other.affine_form / self.affine_form
            new_bounds = Interval(1., 1.) / self.bounds * other
            return MixedAffine(new_affine_form, new_bounds)
        elif isinstance(other, (float, int, np.float64)):
            new_affine_form = other * self.affine_form.inv()
            new_bounds = Interval(1., 1.) / self.bounds * other
            return MixedAffine(new_affine_form, new_bounds)
        else:
            raise Exception

    #returns only an interval NOT an affine interval
    def __abs__(self):
        return abs(self.bounds)


    def __neg__(self):						#implements the standard abstract transformer for negation
        affine_form = self.affine_form * -1
        bounds = self.bounds * -1
        return MixedAffine(affine_form, bounds)

    #this method is used to sample thousands of scalar points that lie within the given interval
    #this method is used to provide the empirical (unsound) point sampling baseline we compare against
    def sample_(self,n=10000):					
        return np.random.uniform(self.bounds.inf,self.bounds.sup,n)
        

def getMixedAffine(l,u):
	return MixedAffine(Affine([l,u]))

def getMixedAffineC(c):
	return MixedAffine(Affine([c,c]))

def liftToMixedAffine(*args):
	result = []	
	for v in args:
		if type(v) is MixedAffine:
			result.append(v)
		elif type(v) in [float,np.float32,np.float64,int]:
			result.append(getMixedAffineC(v))
		else:
			raise Exception

	return tuple(result)
