"""
Stochastic dual gradient ascent optimization for lamnbda
"""

import os
import parameters as p
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rc
rc('font',**{'family':'sans-serif','sans-serif':['Computer Modern Sans serif']})

# use LaTeX fonts in the plot
# plt.rc('text', usetex=True)
# plt.rc('font', family='serif')

# Configure Matplotlib to use LaTeX
plt.rcParams['text.usetex'] = True
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Computer Modern']


from optimization.normalizing_functions import normalizing_functions
from model.expected_power import expected_power
from model.sample_power import sample_power


#%%
def stochastic_gradient_ascent(P_nom_small, T_1, T_0, phi_11_small, phi_01_small, phi_10_small, phi_00_small, pi_nom, transform_mtx, ref, ref_transform):
    
    #%% Perform Stochastic Approximation on \lambda
    
    bch_size = int(1e2)
    batches = int(5e1)

    eps = np.zeros((p.N,bch_size))
    
    lmbda = np.ones((p.N, batches+1))
    lmbda[:, 0] = p.lambda_sa
    lambda_check = lmbda[:, 0] @ transform_mtx
    alpha_plus = np.ones(batches)
    f_lambda = np.ones((p.N, batches+1))
    primal = np.ones(batches)
    dual = np.ones(batches)
    dg_nz = np.ones(batches)
    dg_temp = 2 * p.dg_tol
    
    g, phi_1s, phi_0s = normalizing_functions(ref, P_nom_small, T_1, T_0, phi_11_small, phi_01_small, phi_10_small, phi_00_small, lambda_check)
    
    # Find the tilted transition matrices, P_lambda
    Y_exp, P_lambda, phi_1_1_lambda, phi_0_1_lambda, phi_1_0_lambda, phi_0_0_lambda = expected_power(ref, T_1, T_0, phi_11_small, phi_01_small, phi_10_small, phi_00_small, pi_nom, lambda_check, g)
    
    # Step size
    # num = 0.05
    num = 1
    expt = 0.95
    # alpha_plus[0] = (num / (1))**expt
    alpha_plus[0] = 1

    k = 0
    bch = 0
    # while np.abs(dg_temp) > p.dg_tol:
    for b in range(0, batches-1):
        
        # alpha_plus[bch+1] = np.minimum((num / (bch+1))**expt, 0.1)
        alpha_plus[bch+1] = (num / (bch+1))**expt
        # alpha_plus[bch+1] = 1
        eps_bar = 0
        
        for t in range(1, bch_size):
            
            # Use P_lambda to obtain y_lambda, an 'observed' power consumption trajectory under lambda
            y_lambda = sample_power(pi_nom, P_lambda)
            
            eps[:,t] = p.delta*(transform_mtx @ y_lambda - transform_mtx @ ref / p.num_loads)
            eps_bar = eps_bar + (eps[:,t] - eps_bar) / t

            k+=1
        
        f_lambda[:, bch+1] = - lmbda[:, bch] - p.kappa * eps_bar
        # f_lambda[np.abs(f_lambda[:,bch+1]) > 100, bch+1] = 100

        lmbda[:, bch+1] = lmbda[:, bch] + alpha_plus[bch+1] * f_lambda[:, bch+1]
        # lmbda[np.abs(lmbda[:,bch+1]) > 30, bch+1] = 0

        lambda_check = lmbda[:, bch+1] @ transform_mtx
        
        g, phi_1s, phi_0s = normalizing_functions(ref, P_nom_small, T_1, T_0, phi_11_small, phi_01_small, phi_10_small, phi_00_small, lambda_check)
        
        # Find the tilted transition matrices, P_lambda
        Y_exp, P_lambda, phi_1_1_lambda, phi_0_1_lambda, phi_1_0_lambda, phi_0_0_lambda = expected_power(ref, T_1, T_0, phi_11_small, phi_01_small, phi_10_small, phi_00_small, pi_nom, lambda_check, g)
        
        # Calculate Duality Gap: Primal - Dual > 0        
        primal[bch] = lambda_check @ Y_exp - pi_nom @ np.c_[np.r_[T_1, T_0], np.r_[T_1, T_0]] @ np.log(g[0,:]) + 0.5 * p.kappa @ np.square(transform_mtx @ (Y_exp - ref / p.num_loads))        
        dual[bch] = lmbda[:, bch+1] @ transform_mtx @ ref / p.num_loads - 0.5 * np.square(lmbda[:, bch+1]) @ p.kappa_inv - pi_nom @ np.c_[np.r_[T_1, T_0], np.r_[T_1, T_0]] @ np.log(g[0,:])
        
        dg_nz[bch] = (primal[bch] - dual[bch]) / primal[bch]
        dg_temp = dg_nz[bch]
        
        print('Batch:', bch)
        print("Primal, Dual:", primal[bch], dual[bch])
        print("Normalized duality gap:", dg_nz[bch])
        
        # fig, axarr = plt.subplots(1, 1)        
        # axarr.spines['right'].set_visible(False)
        # axarr.spines['top'].set_visible(False)    
        # axarr.plot(ref, label = r'$r$', linestyle = '-')
        # axarr.plot(ref_transform, label = r'$\hat{r}$', linestyle = '--')
        # axarr.plot(Y_exp[0] * p.num_loads[0], label = r'$N$' + r'$\langle \nu_k, $' + r'$\scriptstyle \mathcal{\tiny{Y}}$' + r'$\rangle$', linestyle = 'dotted')
        # axarr.plot(Y_exp[1] * p.num_loads[1], label = r'$N$' + r'$\langle \nu_k, $' + r'$\scriptstyle \mathcal{\tiny{Y}}$' + r'$\rangle$', linestyle = 'dotted')
        # axarr.set_xticklabels([])
        # axarr.set_xticks([])
        # axarr.tick_params(labelsize = 15)
        # axarr.set_ylabel('kW', fontsize=20)
        # axarr.set_xlabel('{:d} hours'.format(p.thz), fontsize=20)
        # axarr.legend(frameon=False, fontsize=20, bbox_to_anchor=(0.53, 1.15), loc='upper center', ncol = 3)
        
        bch+=1
        
    # Make Polyak-Ruppert legit later
    # m0 = int(np.round(np.size(lmbda,1)/10))
    m0 = int(np.round(bch/10))
    lll = lmbda[:,bch-m0:bch]
    fff = lmbda[:,bch-m0:bch]
    lambda_star = np.average(lll,1)
    f_lambda_star = np.average(fff,1)
    # lambda_star = lmbda[-1]

    #%% Gradient
    fig, axarr = plt.subplots(1, 1)
    # fig.suptitle('LQR Response', fontsize=16)    
    axarr.bar(np.linspace(1,p.K,p.K), f_lambda_star, label = 'Gradient_PR', linestyle = '--')
    axarr.spines['right'].set_visible(False)
    axarr.spines['top'].set_visible(False)    
    axarr.set_xlabel('N', fontsize=20)
    axarr.set_ylabel('Gradient', fontsize=20)
    fig.savefig(os.path.join("Figures", "Gradient_PR.pdf"), format='pdf')

    
    #%%
    return f_lambda[:,0:bch], lambda_star, lmbda[:,0:bch], Y_exp, primal[0:bch], dual[0:bch], dg_nz[0:bch], phi_1_1_lambda, phi_0_1_lambda, phi_1_0_lambda, phi_0_0_lambda, alpha_plus[0:bch]