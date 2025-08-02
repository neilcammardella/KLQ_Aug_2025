"""
Make pretty plots
"""

import os
import parameters as p
import numpy as np
import pickle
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

# Enable interactive mode
plt.ion()

def plots1(ref, ref_transform):
        
    # Reference Signal
    fig, axarr = plt.subplots(1, 1)
    # fig.suptitle('LQR Response', fontsize=16)
    axarr.spines['right'].set_visible(False)
    axarr.spines['top'].set_visible(False)    
    axarr.plot(ref, label = r'$r$', linestyle = '-')
    axarr.plot(ref_transform, label = r'$\hat{r}$', linestyle = '--')
    axarr.set_xticklabels([])
    axarr.set_xticks([])
    axarr.tick_params(labelsize = 15)
    axarr.set_ylabel('kW', fontsize=20)
    axarr.set_xlabel('{:d} hours'.format(p.thz), fontsize=20)
    axarr.legend(frameon=False, fontsize=20, bbox_to_anchor=(0.53, 1.15), loc='upper center', ncol = 3)
    # axarr.set_ylim([23, 36])
    fig.savefig(os.path.join("Figures", "ref.pdf"), format='pdf')    
    return

def plots2(lambda_star, primal, dual, dg_nz):
        
    # lambda^*
    fig, axarr = plt.subplots(1, 1)
    # fig.suptitle('LQR Response', fontsize=16)    
    axarr.bar(np.linspace(1,p.K,p.K), lambda_star, label = r'$\lambda^*$', linestyle = '--')
    axarr.spines['right'].set_visible(False)
    axarr.spines['top'].set_visible(False)    
    axarr.set_xlabel('K', fontsize=20)
    axarr.set_ylabel(r'$\lambda^*$', fontsize=20)
    fig.savefig(os.path.join("Figures", "lambda.pdf"), format='pdf')
    
    # Duality Gap plots
    fig, axarr = plt.subplots(1, 1)
    # fig.suptitle('LQR Response', fontsize=16)
    axarr.spines['right'].set_visible(False)
    axarr.spines['top'].set_visible(False)    
    axarr.plot(primal, label = 'Primal')
    axarr.plot(dual, '--', label = 'Dual')
    axarr.plot(np.nan, 'k:', label = 'NMZ Error')
    axarr.set_xticklabels([])
    axarr.set_xticks([])
    axarr.tick_params(labelsize = 15)
    axarr.set_ylabel('Primal/Dual', fontsize=15)
    axarr.legend(frameon=False, fontsize=15, bbox_to_anchor=(0.53, 1.15), loc='upper center', ncol = 3)
    # axarr.set_ylim([23, 36])
    ax2 = axarr.twinx()
    ax2.spines['top'].set_visible(False)
    ax2.tick_params(labelsize = 15)
    ax2.plot(dg_nz, 'k:', label = 'NMZ Error')
    # ax2.legend(frameon=False, fontsize=25)
    ax2.set_ylabel('NMZ Error', fontsize=15)
    ax2.set_ylim([0,1])
    fig.savefig(os.path.join("Figures", "dg.pdf"), format='pdf')

    return

def plots3(f_lambda, lmbda, alpha_plus):
    
    #%% lambda Trajectory
    fig, axarr = plt.subplots(1, 1)
    # fig.suptitle('LQR Response', fontsize=16)
    axarr.spines['right'].set_visible(False)
    axarr.spines['top'].set_visible(False)
    # axarr.plot(lmbda[1], label = r'$r$', linestyle = '-')
    # axarr.plot(lmbda[2], label = r'$r$', linestyle = '--')
    # axarr.plot(lmbda[10], label = r'$r$', linestyle = ':')
    for i in range(0,p.N):
        axarr.plot(lmbda[i])
    axarr.set_xticklabels([])
    axarr.set_xticks([])
    axarr.tick_params(labelsize = 15)
    axarr.set_xlabel('K', fontsize=20)
    axarr.set_ylabel('lambda', fontsize=20)
    fig.savefig(os.path.join("Figures", "lambda_Trajectory.pdf"), format='pdf')
        
    # SA step size, alpha
    fig, axarr = plt.subplots(1, 1)
    # fig.suptitle('LQR Response', fontsize=16)
    axarr.spines['right'].set_visible(False)
    axarr.spines['top'].set_visible(False)
    axarr.plot(alpha_plus, label = r'$r$', linestyle = '-')
    axarr.set_xticklabels([])
    axarr.set_xticks([])
    axarr.tick_params(labelsize = 15)
    axarr.set_xlabel('i', fontsize=20)
    axarr.set_ylabel('alpha', fontsize=20)
    fig.savefig(os.path.join("Figures", "alpha.pdf"), format='pdf')

    # Gradient Trajectory
    fig, axarr = plt.subplots(1, 1)
    # fig.suptitle('LQR Response', fontsize=16)
    axarr.spines['right'].set_visible(False)
    axarr.spines['top'].set_visible(False)
    # axarr.plot(f_lambda[1], label = 'Gradient', linestyle = '-')
    # axarr.plot(f_lambda[2], label = 'Gradient', linestyle = '--')
    # axarr.plot(f_lambda[10], label = 'Gradient', linestyle = ':')
    # axarr.plot(f_lambda[-1], label = 'Gradient', linestyle = ':')
    for i in range(0,p.N):
        axarr.plot(f_lambda[i])
    axarr.set_xticklabels([])
    axarr.set_xticks([])
    axarr.tick_params(labelsize = 15)
    axarr.set_xlabel('i', fontsize=20)    
    axarr.set_ylabel('Gradient Trajectory', fontsize=20)
    fig.savefig(os.path.join("Figures", "Gradient_Trajectory.pdf"), format='pdf')

    # Gradient
    fig, axarr = plt.subplots(1, 1)
    # fig.suptitle('LQR Response', fontsize=16)
    try:
        axarr.bar(np.linspace(1,p.K,p.K), f_lambda[:,-1], label = 'Gradient', linestyle = '--')
    except:
        # axarr.bar(np.linspace(1,p.K,p.K), f_lambda[:,:], label = 'Gradient', linestyle = '--')
        print("Size of f_lambda:",np.size(f_lambda))
    axarr.spines['right'].set_visible(False)
    axarr.spines['top'].set_visible(False)    
    axarr.set_xlabel('N', fontsize=20)
    axarr.set_ylabel('Gradient', fontsize=20)
    fig.savefig(os.path.join("Figures", "Gradient.pdf"), format='pdf')

    return

def pwr_nrg_plots(Y_exp,ref,ref_transform):
    
    # Use P_lambda to obtain the average power consumption trajectory, and virtual energy, under lambda
    x_t = np.zeros(p.K)

    for k in range(1, p.K-1):
        x_t[k+1] = (1-p.a_th*p.delta)*x_t[k] - (Y_exp[k]-p.p_avg_phys)*p.delta * p.num_loads

    # Power Tracking
    fig, axarr = plt.subplots(1, 1)
    # fig.suptitle('LQR Response', fontsize=16)
    axarr.spines['right'].set_visible(False)
    axarr.spines['top'].set_visible(False)    
    axarr.plot(ref, label = r'$r$', linestyle = '-')
    # axarr.plot(ref_transform, label = r'$\hat{r}$', linestyle = '--')
    axarr.plot(p.n_minus*np.ones(p.K), label = r'$n_-$', linestyle = ':')
    axarr.plot(p.n_plus*np.ones(p.K), label = r'$n_+$', linestyle = ':')
    axarr.plot(Y_exp * p.num_loads, label = r'$N$' + r'$\langle \nu_k, $' + r'$\scriptstyle \mathcal{\tiny{Y}}$' + r'$\rangle$', linestyle = 'dotted')
    axarr.set_xticklabels([])
    axarr.set_xticks([])
    axarr.tick_params(labelsize = 15)
    axarr.set_ylabel('kW', fontsize=20)
    axarr.set_xlabel('{:d} hours'.format(p.thz), fontsize=20)
    axarr.legend(frameon=False, fontsize=20, bbox_to_anchor=(0.53, 1.15), loc='upper center', ncol = 4)
    # axarr.set_ylim([23, 36])
    fig.savefig(os.path.join("Figures", "Tracking.pdf"), format='pdf')

    # Energy Limits
    fig, axarr = plt.subplots(1, 1)
    axarr.spines['right'].set_visible(False)
    axarr.spines['top'].set_visible(False)    
    axarr.plot(p.c_plus*np.ones(p.K), label = r'$c_+$', linestyle = ':')
    axarr.plot(-p.c_plus*np.ones(p.K), label = r'$c_-$', linestyle = ':')
    axarr.plot(x_t, label = 'Virtual SoC', linestyle = '-')
    axarr.set_xticklabels([])
    axarr.set_xticks([])
    axarr.tick_params(labelsize = 15)
    # axarr.set_ylabel('kW', fontsize=20)
    # axarr.set_xlabel('{:d} hours'.format(p.thz), fontsize=20)
    axarr.legend(frameon=False, fontsize=20, bbox_to_anchor=(0.53, 1.15), loc='upper center', ncol = 3)
    # axarr.set_ylim([23, 36])
    fig.savefig(os.path.join("Figures", "Virtual_Energy.pdf"), format='pdf')

    return
        
        