import sys
import numpy as np
from numpy import *
from array import *
from numpy.linalg import *
from scipy.linalg import *
from matplotlib.pyplot import *
from numpy.linalg import *
from scipy.interpolate import *
from tqdm import tqdm
from scipy.signal import lfilter

from mssakit.pca import *
import mssakit.toolbox as tool
import mssakit.time_analysis as time
import warnings

from mssakit.toolbox_mssakit_TB import RC_spatial
from mssakit.varimax_TB import varimax_fun_TB
from mssakit.toolbox_mssakit_TB import rc_diagonal_average
from mssakit.toolbox_mssakit_TB import pc_lfilter
from mssakit.toolbox_mssakit_TB import rc_lfilter
#from mssakit.toolbox_mssakit_TB import PC_RC_mssakit_raw ## not used any longer, but equivalent to pc_lfilter and rc_lfilter.
from mssakit.mssa_red_noise_TB import fit_ar1_pure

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
        self.pre_pca = pre_pca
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
            ##### Apply varimax rotation
            Tv,it,hist = varimax_fun_TB(EV=EV,EW=EW,Sm=Sm,M=M, D=D)                      # Tv = Rotation matrix T from eq. 9 in (GG2011)    
            print(f"varimax iterations {it}")
            EV0 = copy(EV)                                              #retain original USV
            EU0 = copy(EU)
            EW0=  copy(EW)
            self.EV0 = EV0
            self.EW0 = EW0
            self.EU0 = EU0
            self.Sm = Sm
            self.Tv = Tv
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
        if varimax:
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
        self.F = time.dominant_freq(EU,fs=sampling_interval) 
        self.T = 1/(self.F) #
        #self.T, self.sigma_T = time.dominant_period(EU,fs=sampling_interval,uncertainty=True)
        
       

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

                        

    def mcmssa(self, Ns=100,  significance_level=95.0,two_sided = True, ar1_test = 'fit_ar1_pure_trace',
            frame="ST",fast = True,  seed=None): 
        ''' Applying Monte Carlo to the MSSA

        Parameters
        ------------
        Ns : int
            Number of surrogates. The default is 100.
            NOTE: 100 is adequate for a 95% bound, NOT for 99%. With
            method="higher" the 99th percentile of 100 surrogates IS the ensemble
            maximum. Use Ns >= 500 for levels above 97.5.

        significance_level : float, ~90-99
            Level of the significance test. See the NOTE at
            significance_threshhold_upper for how it maps onto a percentile.
        
        frame : str
            "ST" -> Table B1 row 3, scaled target rotation of ST-EOFs (default, suggested by GG2015).
            "T"  -> Table B1 row 4, scaled target rotatio n of T-EOFs.

        two_sided : Bool
            True  -> upper bound at 50 + level/2, lower at 50 - level/2
            False -> upper bound at level, lower at 100 - level

        seed : int | None
            None -> unseeded (production default). An int makes the ensemble
            reproducible.
        Attributes
        ----------
        significance_level, Ns, frame

        siglevel_value : array, shape (2, mssa_modes)
            Rows [lower, upper]: surrogate eigenvalue at each bound, for vertical
            error bars. NOTE: this replaces the old (n_levels, K) array, so plotting
            code that indexes nine percentile rows must be adapted.

        sign_mask : array, shape (mssa_modes,)
            True if the mode is significant at the upper bound AND was tested.

        eigenvalue_suro : numpy.ndarray, shape (Ns, mssa_modes)
            Lambda_Procrustes of each surrogate realisation.

        n_sign : int
            Significant tested modes, same value under the legacy name, and the
            number of excluded modes.

        expected_false_positives : float
            K times the one-sided tail probability implied by the upper bound.
        '''
        y = self.pca_PC if hasattr(self, "pca_PC") else self.ts
        N, D = y.shape
        M = self.M
        L = N - M + 1
        K = self.eigenvalue.size
        
        h = max(L, D * M) # X = h^(1/2) P Sigma E' with # h = max(L, D*M)

        assert self.left_vectors.shape[1] == K, \
            "left_vectors must carry K = min(L, D*M) columns (full_matrices=False)"
        
        rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()

        significance_threshhold_upper = 50 + (significance_level / 2) if two_sided \
            else significance_level
        significance_threshhold_lower = 50 - (significance_level / 2) if two_sided \
            else 100 - significance_level
        #initialise
        siglevel_upper = siglevel_lower = None
        Wn = None
        sign_mask = zeros(K, dtype=bool)                            
        Lambda_Procrustes = zeros((Ns, K))
        #Lambda_Procrustes2 = copy (Lambda_Procrustes)
        idx = hankel(arange(L), arange(N - M, N))
        
        E_at_Sigma = self.right_vectors * sqrt(self.eigenvalue)[None, :]
        P_at_Sigma = self.left_vectors  * sqrt(self.eigenvalue)[None, :]

        #estimate red noise parameters
        if ar1_test not in ('ar1fitcomptr','fit_ar1_pure_trace','fit_ar1_pure_moment'):
            raise ValueError("ar1_test must be one of (ar1fitcomptr,fit_ar1_pure_trace,fit_ar1_pure_moment)")
        if ar1_test == 'fit_ar1_pure_trace':
            if self.pre_pca: 
                alpha, gamma,info = fit_ar1_pure(y = self.pca_PC, M=self.M, cov='trajectory', check = False) #
            else:
                alpha, gamma,info = fit_ar1_pure(y = self.ts, M=self.M, cov='trajectory', check = False) #
        elif ar1_test == 'ar1fitcomptr':
            alpha, gamma = tool.ar1fitcomptr(self.left_vectors, self.trajectory_matrix, n=[])    

        assert np.asarray(alpha).shape == (D,) and np.asarray(gamma).shape == (D,), \
        "ar1fitcomptr must return one (alpha, gamma) per channel, shape (D,)"
        

        #build RedNoise realisations
        WhiteNoise_r = zeros((N, D, Ns))
        RedNoise_r = zeros((N, D, Ns))
        for k in range(D):
            for n in range(Ns):
                temp = rng.normal(0, 1, size=(N))
                WhiteNoise_r[:, k, n] = temp
        for k in range(D):
            RedNoise_r[:, k, :] = lfilter(np.array([sqrt(alpha[k])]), #sqrt because alpha is acutally alpha**2
                                        np.array([1, -gamma[k]]),
                                        WhiteNoise_r[:, k, :], axis=0)   # red noise realizations (r)
        
        for n in tqdm(range(Ns)):
            if fast and D*M > L:
                G  = zeros((L, L))
                ST = zeros((L, K)) if frame == "ST" else None
                for d in range(D):
                    xin = RedNoise_r[:, d, n]
                    Xd  = zeros((L, M))
                    for m in range(M):
                        Xd[:, m] = xin[m:m + L]
                    G += Xd @ Xd.T
                    if frame == "ST":
                        ST += Xd @ E_at_Sigma[d*M:(d+1)*M, :]
                lam2, Ur = np.linalg.eigh(G / h)              # (L, L), cheap
                o_sort   = np.argsort(lam2)[::-1]             # eigh does not sort
                lam2     = np.maximum(lam2[o_sort], 0.0)
                Ur       = Ur[:, o_sort][:, :K]
                sigma_r  = np.sqrt(lam2[:K])
                if frame == "ST":
                    P_proc = (Ur.T @ ST) / sqrt(h)            # == (V Sigma)' target
                else:
                    P_proc = (Ur * sigma_r[None, :]).T @ P_at_Sigma
            else:
                Yn = zeros((L, self.M, D))
                for d in range(D):
                    xin = RedNoise_r[:, d, n]
                    Yn[:, :, d] = xin[idx]
                Yn = np.reshape(Yn.swapaxes(1, 2), (L, D*M))
                if fast:
                    lam2, Ur = np.linalg.eigh((Yn @ Yn.T) / h)
                    o_sort   = np.argsort(lam2)[::-1]
                    lam2     = np.maximum(lam2[o_sort], 0.0)
                    Ur       = Ur[:, o_sort][:, :K]
                    sigma_r  = np.sqrt(lam2[:K])
                    if frame == "ST":
                        E_sigma = (Yn.T @ Ur) / sqrt(h)       # == V Sigma, no /sigma
                        P_proc  = E_sigma.T @ E_at_Sigma
                    else:
                        P_proc  = (Ur * sigma_r[None, :]).T @ P_at_Sigma
                else:  ## original, kept to check fast versions!
                    un, wn, vn = np.linalg.svd(Yn / sqrt(h), full_matrices=False)
                    if frame == "ST":
                        P_proc  = (vn.T[:, :K] * wn[:K][None, :]).T @ E_at_Sigma
                        sigma_r = wn[:K].copy()
                    else:
                        P_proc  = (un[:, :K] * wn[:K][None, :]).T @ P_at_Sigma
                        sigma_r = wn[:K].copy()

            up, _, vp = np.linalg.svd(P_proc, full_matrices=False)
            Te = np.real(up @ vp)
            #Lambda_Procrustes[n, :] = ((sigma_r[:, None] * Te) ** 2).sum(axis=0) == same as below
            Lambda_Procrustes [n,:] = np.diag(Te.T@np.diag(sigma_r**2)@Te)      # eq 11 (GG 2015)

        Wn = Lambda_Procrustes.copy()
        #Wn2 = Lambda_Procrustes2.copy()
        #self.Wn2 = Wn2

        
        siglevel_upper = np.percentile(Wn, significance_threshhold_upper, axis=0, method="higher") #for CI plotting & significance bool
        siglevel_lower =np.percentile(Wn, significance_threshhold_lower, axis=0, method="lower") #for CI plotting
        sign_mask = zeros(K, dtype=bool)
        sign_mask = self.eigenvalue > siglevel_upper
        

        self.significance_level = significance_level
        self.Ns = Ns
        self.frame = frame


        self.siglevel_upper = siglevel_upper
        self.siglevel_lower = siglevel_lower
        self.siglevel_value = np.vstack([siglevel_lower, siglevel_upper])   # (2, K)
        
        self.n_sign = int(sign_mask.sum())
        self.sign_mask = sign_mask

        fp_rate = (100.0 - significance_threshhold_upper) / 100.0
        self.expected_false_positives = fp_rate * K
        
        self.eigenvalue_suro = Wn