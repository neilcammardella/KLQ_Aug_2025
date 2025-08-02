"""
Compute the expected power consumption at each time step k
"""

import parameters as p
import numpy as np

#%%
def expected_power(ref, T_1, T_0, phi_11_small, phi_01_small, phi_10_small, phi_00_small, pi_nom, lambda_check, g):    
    #%%
    

    Y_1 = np.abs(p.p_rated) * np.ones(p.bins)
    Y_0 = np.zeros(p.bins)
    Y = np.ravel([Y_1, Y_0])
    
    Y1 = np.abs(p.p_rated) * np.ones(2*p.bins)
    Y0 = np.zeros(2*p.bins)
    Y_bar = np.zeros(p.K)
    
    # Be careful with indices
    P_lambda = np.zeros((2*p.bins, 2*p.bins, p.K-1))
    
    # Compute Y_bar forwards in time using the tilted transition matrices
    nu = pi_nom
    Y_bar[0] = nu @ Y
    
    check_tr_mtx = np.zeros((p.K-1, 2*p.bins))
    
    for k in range(0, p.K-1):
        
        phi_1_s = np.r_[phi_11_small, phi_10_small]
        phi_0_s = np.r_[phi_01_small, phi_00_small]
        
        g11 = np.concatenate((g[k+1,0:1],g[k+1,0:p.bins-1]))
        g10 = np.concatenate((g[k+1,1:p.bins], g[k+1,p.bins-1:p.bins]))
        g1_plus = np.concatenate((g11, g10))
        tilt1 = np.exp(lambda_check[k+1] * p.delta*(Y1-ref[k+1] / p.num_loads)) * g1_plus / g[k]
        phi_1_s_lambda = phi_1_s * tilt1.reshape(-1, 1)
        
        g01 = np.concatenate((g[k+1,p.bins:p.bins+1],g[k+1,p.bins:2*p.bins-1]))
        g00 = np.concatenate((g[k+1,p.bins+1:2*p.bins], g[k+1,2*p.bins-1:2*p.bins]))
        g0_plus = np.concatenate((g01, g00))

        tilt0 = np.exp(lambda_check[k+1] * p.delta*(Y0-ref[k+1] / p.num_loads)) * g0_plus / g[k]
        phi_0_s_lambda = phi_0_s * tilt0.reshape(-1, 1)
        
        phi_11_lambda_small = phi_1_s_lambda[:p.bins]
        phi_10_lambda_small = phi_1_s_lambda[p.bins:]
        phi_01_lambda_small = phi_0_s_lambda[:p.bins]
        phi_00_lambda_small = phi_0_s_lambda[p.bins:]

        
        P_lambda[:, :, k] = np.r_[np.c_[T_1 * phi_11_lambda_small, T_1 * phi_01_lambda_small],
                                    np.c_[T_0 * phi_10_lambda_small, T_0 * phi_00_lambda_small]]
        
        check_tr_mtx[k,:] = np.sum(P_lambda[:, :, k] , axis = 1)
        if not np.isclose(check_tr_mtx[k,:], 1).all():
            print ('P_lambda Error')
            print (k)

        nu_plus = nu @ P_lambda[:, :, k]
        Y_bar[k+1] = nu_plus @ Y
        nu = nu_plus
        
    
    #%%
    return Y_bar, P_lambda, phi_11_lambda_small, phi_01_lambda_small, phi_10_lambda_small, phi_00_lambda_small
