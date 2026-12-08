import numpy as np
from numpy import *
from scipy.signal import lfilter

def rc_diagonal_average(V, PC, M):
            """Updated RC computation. Takes V, PC, and M."""
            L, nc = PC.shape
            N = L + M - 1
            D = V.shape[0] // M
            RC = np.zeros((N, D, nc))
            for k in range(nc):
                Ej = V[:, k].reshape(D, -1).T
                for j in range(D):
                    E = np.outer(PC[:, k], Ej[:, j])          # (L, M)
                    acc = np.zeros(N)
                    cnt = np.zeros(N)
                    for m in range(M):
                        acc[m:m + L] += E[:, m]
                        cnt[m:m + L] += 1
                    RC[:, j, k] = acc / cnt
            return RC
def RC_spatial(ts,nc, pc_v, RC):
    RC_sp = zeros((ts.shape[0],ts.shape[1],nc))
    vt = transpose(pc_v)
    for i in range(nc):                
        RC_sp[:, :,i]=(RC[:,:,i] @ vt)
    return RC_sp



def pc_lfilter(V, y, M, nc):
    """mssakit PC code
    V = EV
    y = y
    M = M
    nc = nrec
    """
    y = np.asarray(y, float)
    N, D = y.shape
    out = np.empty((N - M + 1, nc))
    for k in range(nc):
        Ej = V[:, k].reshape(D, -1).T          # (M, D)
        a = np.zeros((N, D))
        for j in range(D):
            a[:, j] = lfilter(np.flip(Ej[:, j]), 1, y[:, j])
        out[:, k] = np.sum(a, axis=1)[M - 1:]
    return out

def rc_lfilter(V, PC, M):
    """mssakit RC code"""
    L, nc = PC.shape
    N = L + M - 1
    D = V.shape[0] // M
    RC = np.zeros((N, D, nc))
    for k in range(nc):
        Ej = V[:, k].reshape(D, -1).T
        pc = np.hstack((PC[:, k], np.zeros(M - 1)))
        for j in range(D):
            RC[:, j, k] = lfilter(Ej[:, j], M, pc)
    for i in range(M - 1):
        RC[i, :, :] *= M / (i + 1)
        RC[N - i - 1, :, :] *= M / (i + 1)
    return RC



def PC_RC_mssakit_raw(n_rec, N,D,L,M, EV, y):
    NC = n_rec
    FF=zeros(NC)
    a=zeros((N,D))
    A=zeros((L,NC));
    RC=zeros((N,D,NC))
    ia=0
    for o in range(NC) :
        Ej=(EV[:,o].reshape((D,-1))).T
        for j in range(D):
            a[:,j]=lfilter(flip(Ej[:,j]),1,y[:,j])
        pc=sum(a,axis=1)[M-1:]
        A[:,ia]=pc
        pc=hstack((pc,zeros(M-1)))
        for j in range(D):                   
            RC[:,j,ia]=lfilter(Ej[:,j],M,pc)                #normalisation with factor M (ie * 1/M)    (text under eq. 52 Ghil et al. 2002)  
        ia+=1    
    for i in range(0,M-1):                                  ## some sort of edge corretion for the sliding window ->  (eq 52 -> 11/12 G2002)
        RC[i,:,:]=RC[i,:,:]*M/(i+1)
        RC[N-i-1,:,:]=RC[N-i-1,:,:]*M/(i+1)
    return A, RC