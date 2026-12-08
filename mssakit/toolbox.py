# -*- coding: utf-8 -*-
"""
Created on Fri Dec 28 14:35:57 2012

@author: Olivier, modified by Anita (2023)
"""
from scipy.optimize import fminbound    

from os import chdir
from struct import *
import numpy as np
import random as ra
import math
from numpy import *
from numpy import fft as fft
from matplotlib.pyplot import *
from numpy.linalg import *
from numpy.random import *
from scipy.interpolate import interp1d
from scipy.linalg import *
from scipy.io import *
from scipy.signal import lfilter
from scipy.optimize import fmin

def demean(x, axis=0):
    x = x - mean(x,axis=axis)
    return x

def normalize(x, axis=0):    
    stdx = np.matlib.repmat(std(x,axis=axis), x.shape[axis], 1)
    if axis==1:
        stdx = stdx.T
    x = demean(x)/stdx
    return x, stdx

'''    
def covaVG(X,M=0):
   N=X.size
   if M==0:
      M = N//3
   C = zeros((M))
   X = demean(X)
   C[0] = sum(X**2)/N
   for k in range(1,M):
       C[k]=sum(X[0:-k]*X[k:])/(N-k)
   c=toeplitz(C)
   return c
   
   
def covaBH(X,M=0):
   N=X.size
   if M == 0:
      M = N // 3
   Np = N-M+1
   D = zeros((Np,M))
   X = demean(X)
   for k in range(0,Np):
       D[k,:]=squeeze(X[k:k+M])
   c = dot(transpose(D),D)/Np
   return c
    '''
   
def trace0(x):
    m=mean(diag(x,0))
    return m

def trace1(x):
    m=mean(diag(x,1))
    return m


def ar1fitcomptr(E,xtde,n=[]):
    if len(xtde.shape)>2:
        Ns,M,D=xtde.shape
    else:
        Ns,M=xtde.shape
        D=1
    N=Ns+M-1    
    K=E.shape[1]

    if D==1: 
        C=squeeze(xtde).T@squeeze(xtde)/(N-M+1)
    else:
        C=zeros((Ns,Ns,D))
        for d in range(D):
            C[:,:,d]=xtde[:,:,d]@xtde[:,:,d].T/M
    k=arange(1,N)  
    def Wf(x): # Allan and Smith 1996
        # mus=1.0/N+1.0/N**2*sum(2*(N-k)*x**k) # Bias on surrogate variance eq 9
        mus = -1 / N + 2 / N**2 * \
        ((N - x**N) / (1 - x) -
          (x * (1 - x**(N - 1))) / (1 - x)**2)
        if D==1:
            W=toeplitz(x**arange(M))-mus
        else:
            W=toeplitz(x**arange(Ns))-mus
        # W=matrix(W)
        return W    
    def trace0(x):
        m=mean(diag(x,0))        
        return m
    def trace1(x):
        m=mean(diag(x,1))
        return m
    Kn=[0 if i in n else 1 for i in range(K)]
    Q=E@diag(Kn)@E.T
    gamma=zeros(D)
    alpha=zeros(D)
    if D==1:
        c0hat=trace0(Q@C@Q)
        c1hat=trace1(Q@C@Q)
        def fx(x):
            f=abs(c1hat/c0hat-trace1(Q@Wf(x)@Q)/trace0(Q@Wf(x)@Q))
            return f
        aa=fminbound(fx,0.0,1.0)
        gamma[0]=aa   
        c0tilde=trace0(Q@C@Q)/trace0(Q@Wf(gamma[d])@Q)
        alpha[0]=c0tilde*(1-gamma[d]**2)
    else:
        for d in range(D):
            c0hat=trace0(Q@C[:,:,d]@Q)
            c1hat=trace1(Q@C[:,:,d]@Q)
            def fx(x):
                f=abs(c1hat/c0hat-trace1(Q@Wf(x)@Q)/trace0(Q@Wf(x)@Q))
                return f
            aa=fminbound(fx,0.0,1.0)
            gamma[d]=aa   
            c0tilde=trace0(Q@C[:,:,d]@Q)/trace0(Q@Wf(gamma[d])@Q)
            alpha[d]=c0tilde*(1-gamma[d]**2)
    return alpha,gamma   






