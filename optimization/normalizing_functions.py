"""
Compute the normalizing functions, h, via a backward recursion
"""

import parameters as p
import numpy as np


#%%
def normalizing_functions(ref, P_nom_small, T_1, T_0, phi_11_small, phi_01_small, phi_10_small, phi_00_small, lambda_check):    
    
    #%%
            
    Y_1 = np.abs(p.p_rated) * np.ones(p.bins)
    Y_0 = np.zeros(p.bins)
    Y = np.ravel([Y_1, Y_0])
    g = np.zeros((p.K, 2*p.bins))
    g[-1,:] = 1
        
    phi_1_s = np.r_[phi_11_small, phi_10_small]
    phi_0_s = np.r_[phi_01_small, phi_00_small]
    
    # Compute g backwards in time
    for k in range(p.K-1, 0, -1):

        # g1 = np.concatenate((g[k,0:1],g[k,0:p.bins-1]))
        # g0 = np.concatenate((g[k,p.bins+1:2*p.bins], g[k,2*p.bins-1:2*p.bins]))
        # g_k = np.concatenate((g1,g0))
        # g[k-1,:] = P_nom_small @ (g_k * np.exp(lambda_check[k] * (Y-ref[k] / p.num_loads)))
        
        g[k-1,:] = P_nom_small @ (g[k,:] * np.exp(lambda_check[k] * p.delta*(Y-ref[k] / p.num_loads)))
    
    
    #%%
    return g, phi_1_s, phi_0_s


