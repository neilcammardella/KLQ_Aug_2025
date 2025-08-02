"""
Compute sample variance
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
def lambda_variance(P_nom_small, T_1, T_0, phi_11_small, phi_01_small, phi_10_small, phi_00_small, pi_nom, transform_mtx, ref, ref_transform):
        
    bch_size = int(1e4)

    eps = np.zeros((p.N,bch_size))
    
    lambda_check = p.lambda_sa @ transform_mtx
    
    # Find the Lagrange multipliers g
    g, phi_1s, phi_0s = normalizing_functions(ref, P_nom_small, T_1, T_0, phi_11_small, phi_01_small, phi_10_small, phi_00_small, lambda_check)
    
    # Find the tilted transition matrices, P_lambda
    Y_exp, P_lambda, phi_1_1_lambda, phi_0_1_lambda, phi_1_0_lambda, phi_0_0_lambda = expected_power(ref, T_1, T_0, phi_11_small, phi_01_small, phi_10_small, phi_00_small, pi_nom, lambda_check, g)
    
    for t in range(0, bch_size):
    
        # Use P_lambda to obtain y_lambda, an 'observed' power consumption trajectory under lambda
        y_lambda = sample_power(pi_nom, P_lambda)
        
        eps[:,t] = p.delta*(transform_mtx @ y_lambda - transform_mtx @ ref / p.num_loads)

    sq_error = [(row-mean)**2 for row, mean in zip(eps, np.mean(eps, axis=1))]
    eps_variance = np.mean(sq_error, axis=1)
    mx_var = np.argmax(eps_variance)
    print("mv", mx_var)

    #%% Variance
    fig, axarr = plt.subplots(1, 1)
    axarr.bar(np.linspace(1,p.N,p.N), eps_variance, label = 'Variance')
    axarr.spines['right'].set_visible(False)
    axarr.spines['top'].set_visible(False)    
    axarr.set_xlabel('N', fontsize=20)
    axarr.set_ylabel('Variance', fontsize=20)
    fig.savefig(os.path.join("Figures", "Variance.pdf"), format='pdf')

    fig, axarr = plt.subplots(1, 1)
    axarr.hist(eps[mx_var,:], bins = 30, label = 'Histogram')
    axarr.spines['right'].set_visible(False)
    axarr.spines['top'].set_visible(False)    
    axarr.set_xlabel('N', fontsize=20)
    axarr.set_ylabel('Histogram', fontsize=20)
    fig.savefig(os.path.join("Figures", "Histogram.pdf"), format='pdf')


    # # Use P_lambda to obtain the average power consumption trajectory, and virtual energy, under lambda
    # Y = np.ravel([np.abs(p.p_rated)*np.ones(p.bins), np.zeros(p.bins)])
    # avg_power = pi_nom @ Y
    # a_th = 1 / (p.r_th*p.c_th)
    # b_th = p.cop / p.c_th

    # # Power and energy limits
    # n_plus = p.num_loads*p.p_rated
    # n_minus = 0
    # c_plus = min(p.num_loads*p.delta/b_th, p.num_loads*(p.p_rated-avg_power)/a_th)
    # c_minus = min(p.num_loads*p.delta/b_th, p.num_loads*avg_power/a_th)

    # x_t = np.zeros(p.K)
    # x_t[0] = 0

    # for k in range(1, p.K-1):
    #     x_t[k+1] = (1-a_th*p.delta)*x_t[k] - (Y_exp[k]-avg_power)*p.delta * p.num_loads

    
    #%% Tracking
    # fig, axarr = plt.subplots(1, 1)
    # # fig.suptitle('LQR Response', fontsize=16)
    # axarr.spines['right'].set_visible(False)
    # axarr.spines['top'].set_visible(False)    
    # axarr.plot(n_plus*np.ones(p.K), label = r'$n_+$', linestyle = ':')
    # axarr.plot(n_minus*np.ones(p.K), label = r'$n_-$', linestyle = ':')
    # axarr.plot(ref, label = r'$r$', linestyle = '-')
    # axarr.plot(Y_exp * p.num_loads, label = r'$N$' + r'$\langle \nu_k, $' + r'$\scriptstyle \mathcal{\tiny{Y}}$' + r'$\rangle$', linestyle = 'dotted')
    # axarr.set_xticklabels([])
    # axarr.set_xticks([])
    # axarr.tick_params(labelsize = 15)
    # axarr.set_ylabel('kW', fontsize=20)
    # axarr.set_xlabel('{:d} hours'.format(p.thz), fontsize=20)
    # axarr.legend(frameon=False, fontsize=20, bbox_to_anchor=(0.53, 1.15), loc='upper center', ncol = 4)
    # # axarr.set_ylim([23, 36])
    # fig.savefig(os.path.join("Figures", "Tracking.pdf"), format='pdf')


    # #%% Energy Limits
    # fig, axarr = plt.subplots(1, 1)
    # axarr.spines['right'].set_visible(False)
    # axarr.spines['top'].set_visible(False)    
    # axarr.plot(c_plus*np.ones(p.K), label = r'$c_+$', linestyle = ':')
    # axarr.plot(-c_minus*np.ones(p.K), label = r'$c_-$', linestyle = ':')
    # axarr.plot(x_t, label = 'Virtual SoC', linestyle = '-')
    # axarr.set_xticklabels([])
    # axarr.set_xticks([])
    # axarr.tick_params(labelsize = 15)
    # # axarr.set_ylabel('kW', fontsize=20)
    # # axarr.set_xlabel('{:d} hours'.format(p.thz), fontsize=20)
    # axarr.legend(frameon=False, fontsize=20, bbox_to_anchor=(0.53, 1.15), loc='upper center', ncol = 3)
    # # axarr.set_ylim([23, 36])
    # fig.savefig(os.path.join("Figures", "Virtual_Energy.pdf"), format='pdf')

    return