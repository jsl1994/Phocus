from helpers import *

def burgers_cfl_check(row,dx,dt):
	K_inv = dx/dt
	func = K_inv
	return all([(max(abs(x[0]),abs(x[1])) <= func) for x in row])


def LWR_cfl_check(row,dx,dt):
	K_inv = dx/dt
	return all([(max(abs(1-2*x[0]),abs(1-2*x[1])) <= K_inv) for x in row])

def chezy_cfl_check(row,dx,dt):
	K_inv = dx/dt
	func = K_inv/1.5
	return ([(max(abs(np.sqrt(x[0])),abs(np.sqrt(x[1]))) <= func) for x in row])
	

def cubic_cfl_check(row,dx,dt):
	K_inv = dx/dt
	func = K_inv/3.
	#return all([(max(abs(x[0]**2),abs(x[1]**2)) <= func) for x in row]) 
	return all([(max(abs(x[0]),abs(x[1])) <= np.sqrt(func)) for x in row])

def trilinear_cfl_check(row,dx,dt):
	return dt/dx<=1


def buckley_leverett_cfl_check(row,dx,dt):
	return dt/dx<=(1/2.5)
