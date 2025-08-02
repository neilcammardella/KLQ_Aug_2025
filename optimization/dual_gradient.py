"""
Compute gradient of the dual and the normalized duality gap
"""

import parameters as p
import numpy as np

from optimization.normalizing_functions import normalizing_functions
from model.expected_power import expected_power


#%%
def dual_gradient(P_nom_small, T_1, T_0, phi_11_small, phi_01_small, phi_10_small, phi_00_small, lambda_check, pi_nom, transform_mtx, ref, lambda_otr, lambda_inr):
    
    #%%
    
    # Find the Lagrange multipliers g
    g, phi_1s, phi_0s = normalizing_functions(ref, P_nom_small, T_1, T_0, phi_11_small, phi_01_small, phi_10_small, phi_00_small, lambda_check)
    
    # Calculate the expected power consumption at each time step
    Y_exp, P_lambda, phi_1_1_lambda, phi_0_1_lambda, phi_1_0_lambda, phi_0_0_lambda = expected_power(ref, T_1, T_0, phi_11_small, phi_01_small, phi_10_small, phi_00_small, pi_nom, lambda_check, g)
    
    grad_phi = transform_mtx @ ref / p.num_loads - lambda_inr * p.kappa_inv - transform_mtx @ Y_exp
    # grad_phi_rgz = grad_phi - np.linalg.norm(lambda_inr - lambda_otr) / p.pop
    grad_phi_rgz = grad_phi - (lambda_inr - lambda_otr) / p.pop
    
    # Calculate Duality Gap - Primal minus Dual > 0
    p_KL1 =     lambda_check @ Y_exp
    p_KL2 =     - pi_nom @ np.c_[np.r_[T_1, T_0], np.r_[T_1, T_0]] @ g[0,:]
    p_KL =      p_KL1 + p_KL2
    p_track =   0.5 * p.kappa @ np.square(transform_mtx @ (Y_exp - ref / p.num_loads))
    primal =    p_KL + p_track
    
    d_lTr = lambda_otr @ transform_mtx @ ref / p.num_loads
    d_nrm = - 0.5 * np.square(lambda_otr) @ p.kappa_inv
    d_inr = - pi_nom @ np.c_[np.r_[T_1, T_0], np.r_[T_1, T_0]] @ g[0,:]
    dual  = d_lTr + d_nrm + d_inr
    
    dg_nz = (primal - dual) / primal
    

    # Calculate step size matrix using Lipschitz constant
    # lc = np.abs(transform_mtx @ ref / p.num_loads) + p.lambda_max * p.kappa_inv + np.abs(p.p_rated) * np.abs(transform_mtx) @ np.ones(p.K)
    # step = np.diag(np.reciprocal(lc))
    step = np.diag(np.repeat(p.ss, p.N))
        
    
    #%% 
    return Y_exp, grad_phi, grad_phi_rgz, primal, dual, dg_nz, step


