import numpy as np


q0 = np.array([1,0],dtype=complex)
q1 = np.array([[0,1]],dtype=complex)

p_x = np.array([[0,1],[1,0]])
p_z = np.array([[1,0],[0,-1]])
H = np.array([[1,1],[1,-1]])/np.sqrt(2)


def r_y(tita):

    s = np.sin(tita/2)
    c = np.cos(tita/2)

    return np.array([[c,-s],[s,c]])

state = q0.copy()
state = np.matmul(H,state)
state = np.matmul(r_y(np.pi/2),state)

probs = np.abs(state)**2

def exp_Z(state):

    return float((np.conj(state)@p_z@state).real)

print(exp_Z(state))

print(probs)