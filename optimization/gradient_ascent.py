"""
Dual gradient ascent optimization for lamnbda
"""

import parameters as p
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rc
rc('font',**{'family':'sans-serif','sans-serif':['Computer Modern Sans serif']})

# use LaTeX fonts in the plot
plt.rc('text', usetex=True)
plt.rc('font', family='serif')


from optimization.dual_gradient import dual_gradient

#%%
def gradient_ascent(P_nom_small,T_1, T_0, phi_11_small, phi_01_small, phi_10_small, phi_00_small, pi_nom, transform_mtx, ref, ref_transform):
    
    #%% Perform Gradient Ascent    
   
    lambda_t = p.lambda_ga
    lambda_check = lambda_t @ transform_mtx
    
    primal = np.zeros(100000) * np.nan
    dual = np.zeros(100000) * np.nan
    dg_nz = np.zeros(100000) * np.nan
    dg_temp = 100
    
    gp_tol = 5e-3
    # gp_tol = 9e-2
    grad_phi = 1e3
    grad_phi_rgz = 1e3
    
    i = 1
    k = 1
    # while i < 5:
    # while np.abs(dg_temp) > p.dg_tol:
    while np.max(abs(grad_phi)) > gp_tol:
                  
        Y_exp, grad_phi, grad_phi_rgz, pp, dd, dg_temp, step = dual_gradient(P_nom_small, T_1, T_0, phi_11_small, phi_01_small, phi_10_small, phi_00_small, lambda_check, pi_nom, transform_mtx, ref, lambda_t, lambda_t)
            
        lambda_t = lambda_t + step @ grad_phi
        lambda_check = lambda_t @ transform_mtx
        Y_exp, grad_phi, grad_phi_rgz, primal[i], dual[i], dg_temp, step = dual_gradient(P_nom_small, T_1, T_0, phi_11_small, phi_01_small, phi_10_small, phi_00_small, lambda_check, pi_nom, transform_mtx, ref, lambda_t, lambda_t)    
        dg_nz[i] = dg_temp

        print("Primal, Dual:", primal[i], dual[i])
        print("Normalized duality gap:", dg_nz[i])
        print("inf-norm of grad_phi:", np.max(abs(grad_phi)))
        
        i+=1
    
    lambda_star = lambda_t 
    
    #%%
    return lambda_star, Y_exp, primal, dual, dg_nz