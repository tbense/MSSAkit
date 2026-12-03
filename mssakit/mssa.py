import sys
import numpy as np
import scipy as sc
from numpy import *
from array import *
from numpy.linalg import *
from scipy.linalg import *
from matplotlib.pyplot import *
import matplotlib as mpl
from numpy.linalg import *
from scipy.interpolate import *
from tqdm import tqdm
from scipy.signal import lfilter,periodogram
from matplotlib.ticker import (AutoMinorLocator, MultipleLocator)

from mssakit.pca import *
import mssakit.toolbox as tool
import mssakit.time_analysis as time
import warnings

from mssakit.toolbox_mssakit_TB import rc_diagonal_average
from mssakit.toolbox_mssakit_TB import pc_lfilter
from mssakit.toolbox_mssakit_TB import rc_lfilter
from mssakit.toolbox_mssakit_TB import PC_RC_mssakit_raw
from mssakit.toolbox_mssakit_TB import RC_spatial


class mssa:
    '''Performs MSSA decomposition on multivariate time series.
    Multivariate time series should have observations in columns and time series
    indices in rows.
    
    Parameters
    ------------
    ts : numpy.ndarray : (time_steps, channels)
        Time series array.
        
    M : int | None
        The window size parameter controls the dimensionality of the trajectory
        matrices constructed for each timeseries (and then stacked). Timeseries
        are converted into trajectory matrices through "hankelization", where
        columns and rows represent different "windows" of the timeseries,
        incrementing across the timeseries. With window_size = M, the resulting
        trajectory matrix of a timeseries vector (N) will be of shape (M, K), where
        K = N - M + 1. As such, window_size should be no greater than N // 2. If
        left as None, MSSA will select N // 3.
        
   n_rec : int | None
        The number of the reconstructed components that is generated from the MSSA process. The default is 50.
        
    pre_pca : boolean
        PCA is applied to the data before applying MSSA to reduce its dimension. The default is False.
    
    n_pc : int | None
        The number of the PCs that is kept and used for the MSSA process. The default is all PCs.
    
    varimax : boolean
        The option to apply varimax rotation in MSSA. The default is False.
    
    t : numpy.array (optional)
        The time indicator of array ts.
        
    sampling_interval : int
        The sampling interval of the time series. The default is 1.
        
    
    Attributes
    ----------
    ts : numpy.ndarray
        The input of the time series.     
    
    pca_PC : numpy.ndarray
        The set of PCs that is selected from the pre-PCA, if pre_pca is selected.
    
    pca_u : The set of left singular vectors that is selected from the pre-PCA.

    pca_v : The set of right singular vectors that is selected from the pre-PCA.

    pca_s : The set of singular values that is selected from the pre-PCA.

    Eigenvalue = pc_s**2, var_expl = Eigenvalue / sum(Eigenvalue). 
    pca_RC = usv: RC = pc_u[:,:n_components] @ diag(pc_s[:n_components]) @ transpose(pc_v[:,:n_components])

    t : array
        The given time index of the time series. If t is not given, the time index will
        be replaced with the i-index point.
    
    sampling_interval : int
        The given sampling interval of the time series.
    
    M : int
        The given windows size used in the MSSA.        
    
    trajectory_matrix : numpy.ndarray
        The resulting trajectory matrix in the MSSA
    
    left_vectors : numpy.ndarray
        The resulting left singular vectors from SVD of the trajectory matrix, also familiar with Time-EOF.
        If varimax, then left_vectors are the rotated vectors U* = U@T.
    
    right_vectors : numpy.ndarray
        The resulting right singular vectors from SVD of the trajectory matrix, also familiar with SpaceTime-EOF.
        If varimax, then right_vectors are the rotated vectors V* = V@T.

    singularvalue : numpy.array
        The resulting singular values from SVD of the trajectory matrix.
        If varimax, then singularvalue = the rotated singular values diag (Tv.T @ singularvalues @ Tv). 
        Use these to reconstruct the trajectory matrix. Do not use these as measure of total variance (!).
    
    eigenvalue : numpy.array
        The eigenvalues of the trajectory matrix (singularvalue ** 2).
        If varimax, eigenvalue = the rotated eigenvalues. These contain the variance. If varimax, sqrt(eigenvalue) != singularvalue.
    
    mssa_PC : numpy.ndarray
        The Time-PC from the MSSA.
    
    mssa_RC : numpy.ndarray
        The reconstruction of MSSA in the original multi-channel data
        (or PCA components if the pre_pca is selected). The dimension of this 
        matrix is (N, D, rank), where N is the number of observations, D is 
        the number of channels, and rank is the number of components selected to keep.
    
    mssa_RC_spatial : numpy.ndarray
        The reconstruction of MSSA in the original multi-channel data, if the pre_pca is selected.
        The dimension of this matrix is (N, D, rank), where N is the number
        of observations, D is the number of channels, and rank is the
        number of components selected to keep.
    
    F : numpy.array
        The dominant frequency of the T-EOF.
    
    T : numpy.array
        The dominant period of the T-EOF.
    
    sigma_T : numpy.array
        The period uncertainty of the obtained dominant period.
    '''       
    


    def __init__(self,
                 ts,                 
                 M=None,
                 n_rec=30,
                 pre_pca=False,
                 n_pc=None,
                 varimax=False,
                 t=None,
                 sampling_interval=1,
                 run_with_checks=False):
        
        self.ts = ts #data (time, channels)
        self.t = squeeze(t) #time_values
        self.sampling_interval = sampling_interval
        
        if pre_pca: # perform initial PCA, used as input to MSSA
            ts_pca = pca(ts)
            pc = ts_pca.PC
            
            if n_pc is None:
                n_pc = pc.shape[0]            
            y = pc[:,:n_pc]
            vr = ts_pca.v[:,:n_pc]
            
            self.pca_PC = copy(y) 
            self.pca_u = copy(ts_pca.u[:,:n_pc])
            self.pca_v = copy(vr)
            self.pca_s = ts_pca.s[:n_pc]
            self.pca_n_pc = n_pc

        else:
            y = copy(ts)
        
        if M is None:
            M = y.shape[0] // 3

        N,D = y.shape
        for k in range(D): # remove mean from each y
            y[:,k]-=mean(y[:,k])
        
        self.M = M    # Window size
        self.N = N    #time steps
        self.D = D    #Channels
        L = int(N-M+1)     # Adjusted window size N'=L=N-M+1
        self.L = L
        
        # creating trajectory matrix
        idx = hankel(arange(L),arange(N-M,N)) 
        xtde = zeros((L,M,D))           # trajectory matrix X 
        for d in range(D):
            xin = y[:,d]    
            xtde[:,:,d] = xin[idx]            
        self.trajectory_matrix = xtde
        
        xtde = reshape(xtde.swapaxes(1,2),(N-M+1,D*M)) # reshape trajectory matrix into X (L, M*D) , ie by stacking the lagged copies of the matrix behind each other
        
        #  perform MSSA by applying SVD to the trajectory matrix, devided by sqrt(D*M) to make the singular values squared compare directly to variance explained.
        #  Applying SVD directly on trajectory matrix X gives us the singular vectors (left, EU and right EV^T) which represent T-EOFs and ST-EOFs as well as the singular values Lamda_D.
        #  right singular vectors EV=E_d . (eq 4 AS96), eq2 GG15

        EU,EW,EV = svd(xtde/sqrt(D*M),full_matrices=False)
        EV = EV.T
        
        # rank sort
        ks = EW.argsort()[::-1]
        EW = EW[ks]
        EV = (EV[:,ks])
        EU = (EU[:,ks])
        eigval = EW**2          # eigenvalues = singular values squared. Note this does not hold after varimax rotation.
        
        if varimax:            
            # Rotate only the components with % of eigenvalues > 1%
            Sm = nonzero(eigval/sum(eigval)>0.01)[0][-1]+1              # select the index Sm where % explained>= 1%
            
            EVsc = EV[:,:Sm]@diag(EW[:Sm])                              # cross product eigenvectors EV with singular values to scale them appropriately
            EVr = zeros((M,D,Sm))                                       # create empty arrar of size M,D3,Sm and place values of EVsc in there
            for k in range(Sm):
                EVr[:,:,k] = reshape(EVsc[:,k],(D,M)).T                 # EVr corresponds to S in Groth and Ghil 2011
                
            ##### Apply varimax rotation
            dummy,Tv = tool.varimax_fun((EVr))                      # Tv = Rotation matrix T from eq. 9 in (GG2011)                                              #, see toolbox.varimax_fun for annotations. Also Groth & Ghil 2011. 
            EV0 = copy(EV)                                              #retain original USV
            EU0 = copy(EU)
            self.EV0 = EV0
            self.Tv = Tv
            EW0 = EW.copy()
            eigval0 = copy(eigval)

            #rotate EV, EU
            EV[:,:Sm] = EV[:,:Sm] @ Tv                                  # Update the first Sm eigenvectors (non normalised = EV) by applying formula 9 (GG11) 
            EU[:,:Sm] = EU[:,:Sm]@Tv
            #EW[:Sm] = diag(Tv.T@diag(EW[:Sm])@Tv)       #mssakit - wrong because eq 12. requires eigenvalues, not singular values.
            eigval[:Sm] =    diag(Tv.T@diag(eigval[:Sm])@Tv) # eq12 GG11, diagonalised to get eigenvalues(!)
            
            EW_wrong = sqrt(eigval) #NEVER USE EW AFTER THIS EXCEPT FOR CHECKS
                # Usually, EW =sqrt(eigval). But no longer holds due to the rotation ->
                # Lambda_rot = Tv^T @ Lambda @ Tv (eq 12 GG11).
                # sqrt(eigval) is now no longer the same as
                # Singularvalues = T^T S T (below). Thus we compute the true, post rotation singular values:
            # compute rotated singular values            
            S_full = np.diag(EW0).astype(complex)          # (L,L), 
            S_rot_Sm  = Tv.T @ (EW0[:Sm, None] * Tv)          # (Sm, Sm), full Tᵀ Σ T
            S_full[:Sm, :Sm] = S_rot_Sm                       # place varimax EWs into full EW
            #S_rotated = np.diag(S_full)                       # Singular values
            X_rot = (EU @ S_full @ EV.T) * np.sqrt(D * M)  # compute X_rot and check if same as xtde

            # sort again based on eigval.
            ks = eigval.argsort()[::-1]
            EW_wrong, eigval = EW_wrong[ks], eigval[ks]      
            EV, EU     = EV[:, ks], EU[:, ks] # now the rotated Eigenvectors *
            P = diag(ones(S_full.shape[0]))[ks]        # rows of the identity, reordered by ks
            S_full = P @ S_full @ P.T                  # same permutation on both axes
            S_rotated_sorted = np.diag(S_full)       # now aligned with EV/EU/eigval


            X_rot      = X_rot[:, :]  # product is invariant; PC uses the sorted EV
            #EV = real(EV)
            #EU = real(EU)
            
        self.left_vectors = EU
        self.right_vectors = EV
        self.singularvalue = S_rotated_sorted
        self.eigenvalue = eigval
        self.var_expl_mssa =  np.around((self.eigenvalue / self.eigenvalue.sum() * 100),3) # store amount of variance that is explained by each ST-PCs

        #Compute the MSSA PC, RC, and RC spatial
        NC = n_rec

        PC_rot = xtde @ EV[:,:NC] # PC = X @ V
        RC_rot = rc_diagonal_average(V=EV, PC = (PC_rot), M=M) 
        self.mssa_PC = PC_rot
        self.mssa_RC = RC_rot
        if pre_pca:
            RC_rot_Spatial = RC_spatial(ts = ts, nc = n_rec, pc_v = self.pca_v, RC = RC_rot)
            self.RC_rot_spatial = RC_rot_Spatial

        #Compute freq stats from eigenvectors instead of the MSSA PCs
        #self.F = time.dominant_freq(A,fs=sampling_interval)
        #self.T, self.sigma_T = time.dominant_period(A,fs=sampling_interval,uncertainty=True)
        if M*D >L: #left vectors are eigenbase - > EU
                self.F = time.dominant_freq(EU,fs=sampling_interval) 
                self.T, self.sigma_T = time.dominant_period(EU,fs=sampling_interval,uncertainty=True)

        elif L > M*D: #right vectors form eigenbase -> EV
                self.F = time.dominant_freq(EV,fs=sampling_interval) 
                self.T, self.sigma_T = time.dominant_period(EV,fs=sampling_interval,uncertainty=True)        
       

        if run_with_checks:
            print("Variance_conserved?")
            print(f"sum eigval0 {(eigval0[:Sm]).sum()}")
            eigval_check = (Tv**2).T @ eigval0[:Sm] 
            print((eigval[:Sm].sum()))
            print((eigval_check[:Sm].sum()))

            print("Trajectory matrix conserved?")
            print("max|X_rot - xtde| = %.2e" % np.abs(X_rot - xtde).max()) #
            print(np.abs((EU @ S_full @ EV.T)*np.sqrt(D*M) - xtde).max())   #


            def chk(name, a, b, rtol=1e-9):
                a, b = np.asarray(a), np.asarray(b)
                scale = max(np.abs(b).max(), 1e-30)
                err = np.abs(a - b).max() / scale
                print(f"{name:<40s} rel err = {err:.2e}  {'OK' if err <= rtol else 'FAIL'}")

            print("max|imag(xtde)| = %.1e" % np.abs(xtde.imag).max())

            # rotation and frames
            chk("Tv^T Tv = I",               Tv.T @ Tv,                 np.eye(Sm))
            chk("EV block orthonormal",      EV[:, :Sm].T @ EV[:, :Sm], np.eye(Sm))
            chk("EU block orthonormal",      EU[:, :Sm].T @ EU[:, :Sm], np.eye(Sm))
            chk("block subspace invariant",  EV[:, :Sm] @ EV[:, :Sm].T,
                                            EV0[:, :Sm] @ EV0[:, :Sm].T)

            # variance: elementwise, not the trace
            lam_ref = (Tv**2).T @ eigval0[:Sm]
            chk("§* trace",             eigval[:Sm].sum(), eigval0[:Sm].sum())
            print("block boundary intact:", np.array_equal(np.sort(ks[:Sm]), np.arange(Sm)))
            print("Jensen sign holds:",
                (EW_wrong[:Sm]**2 - S_rotated_sorted[:Sm]**2 >= -1e-12).all())

            # trajectory matrix, before and after the permutation
            chk("X_rot vs xtde",             X_rot, xtde)
            chk("permuted USV^T vs xtde",    (EU @ S_full @ EV.T)*np.sqrt(D*M), xtde)

            # PC / RC routes
            PC_lf = pc_lfilter(V=EV, y=y, M=M, nc=n_rec)
            chk("PC matmul vs lfilter",      PC_rot, PC_lf)
            RC_lf = rc_lfilter(V=EV, PC=PC_lf, M=M)
            chk("RC diag-avg vs lfilter",    RC_rot, RC_lf)
            chk("RC first M-1 rows",         RC_rot[:M-1], RC_lf[:M-1])
            chk("RC last M-1 rows",          RC_rot[-(M-1):], RC_lf[-(M-1):])

            # end-to-end: all modes must rebuild the demeaned data
            RC_all = rc_diagonal_average(V=EV, PC=xtde @ EV, M=M)
            chk("sum RC (all modes) = y",    RC_all.sum(2), y)

            if pre_pca:
                chk("RC spatial", self.RC_rot_spatial,
                    RC_spatial(ts=ts, nc=n_rec, pc_v=self.pca_v, RC=RC_lf))

                        

    def mcmssa(self, Ns=100, norotate=[]):        
        ''' Applying Monte Carlo to the MSSA
                
        Parameters
        ------------    
        Ns : int
            Number of surrogates. The default is 100.
        
        norotate : list
            The list of index of non-rotated T-EOF. The default is []
               

        Atributes
        ---------
        Ns : surrogates
        
        n_sign_95 : number of significant st-pcs above 95% percentile

        siglevel_value : array, shape (sign_perct, mssa_modes) -> contain the surrogate eigenvalue at the percentages in sign_use to plot vertical error bars in spectral plots. 

        self.sign_mask : array, shape (sign_perct, mssa_modes) -> True if significant at given level
        
        eigenvalue_suro : numpy.ndarray
            The eigenvalue of the surrogates
        
        '''
        if hasattr(self, 'pca_PC'):
            y = self.pca_PC
        else:
            y = self.ts
        self.Ns = Ns # retrievable attribute    
        N,D = y.shape

        M = self.M
        L = N - M+1
        N2 = max(L,D*M)        
        
        iin=0 # initiate loop        
        nn0 = [0]
        nn = []

        while (len(nn0)!=len(nn)) and (iin<3):            
            nn0 = copy(nn)
            
            alpha,gamma = tool.ar1fitcomptr(self.left_vectors,self.trajectory_matrix,n=norotate)   ### estimate alpha and gamma parameter to create red noise realizations. 
            #                                                                                       Norotate contains significant T-EOFs (?) that are excluded from the data that the red noise parameters are fit to.
            #                                                                                       Following AS1996 and GG2015 methodology regarding composite null-hypothesis
            #  for annotations, see tool.ar1fitcomptr            
            r = np.zeros((N,D,Ns))
            #Wn = zeros((Ns,self.left_vectors.shape[1]))
            R = np.zeros((N,D,Ns))
            for k in range(D):                                                                          # white noise realizations (R)
                for n in range(Ns):
                    temp=np.random.default_rng().normal(0, 1, size=(N))
                    R[:,k,n]=temp
            
            idx=hankel(np.arange(L),np.arange(N-M,N))
            for k in range(D):       
                r[:,k,:] = lfilter(np.array([np.sqrt(alpha[k])]),np.array([1,-gamma[k]]),R[:,k,:],axis=0)    # red noise realizations (r)
                                                                                                          ## square root of alpha is used to ensure the variance of red noise is correctly scale      
            
            Lambda_Procrustes = np.zeros((Ns,self.left_vectors.shape[1]))
            for n in tqdm(range(Ns)):                               
                Yn = np.zeros((L,self.M,D))
                for d in range(D):
                    xin = r[:,d,n]
                    Yn[:,:,d] = (xin[idx])
                Yn = np.reshape(Yn.swapaxes(1,2),(L,D*M))
                un,wn,vn = svd(Yn/np.sqrt(N2),full_matrices=False)                                 # Yn is the trajectory matrix of each surrogate (L, M, D) - Reshaped to 2D -> (L, D*M). Normalized by the maximum of L & D*M
                vn = vn.T
                                                                                                # These steps introduce the Procrustes rotation... formulas from Groth&Ghil 2015
                pn = (un@np.diag(wn)).T@(self.left_vectors@np.diag(self.singularvalue))               # eq 10B (GG2015): E_r = U_n, Sigma_R = wn ), self.left_vectors (= data_left_singular_vectors = EU, self.singuularvalue = EW )
                                                                                                # (E_r @ Sigma_R)^T @   E_data @ Sigma_data  == USV'
                up,sp,vp = svd(pn)                                                              # eq 10b right hand side gives U S V' 
                Te = np.real(up)@np.real(vp)                                                          # eq 10a  , thus
                #Wn_wrong[n,:] = np.diag(Te.T@np.diag(wn)@Te)**2                                             # eq 11 (!) squared -> directly calculates eigenvalue instead of singular value (see below: self.eigenvalue_suro = Wn)
                Lambda_Procrustes [n,:] = np.diag(Te.T@np.diag(wn**2)@Te)   
                Wn = Lambda_Procrustes.copy()
            iin+=1
            per_choice = np.asarray([1, 2.5, 5, 10, 50, 90, 95, 97.5, 99])
            self.per_choice = per_choice

            n_levels = len(per_choice)          # 9
            K = self.eigenvalue.size            # = left_vectors.shape[1]

            # --- significance thresholds, vectorised over modes -------------------
            Wn_sorted = np.sort(Wn, axis=0)                              # (Ns, K)
            idx = np.minimum((Ns * per_choice / 100).astype(int), Ns - 1)  # clamp
            siglevel_val = Wn_sorted[idx, :]                             # (n_levels, K)

            # --- boolean significance mask ---------------------------------------
            # sign_mask[i, k] is True  <=>  eigenvalue[k] > siglevel_val[i, k]
            sign_mask = self.eigenvalue[None, :] > siglevel_val           # (n_levels, K) bool

            # --- single headline count -------------------------------------------
            i95 = int(np.where(per_choice == 95)[0][0])
            n_sign_95 = int(sign_mask[i95].sum())

            self.siglevel_value = siglevel_val
            self.sign_mask = sign_mask
            self.n_sign_95 = n_sign_95
