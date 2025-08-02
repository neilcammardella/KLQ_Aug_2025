"""
KLQ Control of Flexible Loads
Now, mimicking event-triggered sampling with a symmetric load under deterministic nature - (fully ETS next)
Solve using gradient ascent or stochastic gradient ascent
By Neil Cammardella
"""

# Initialize parameters, import functions & packages
import os
import time
tic = time.perf_counter()
import parameters as p
import numpy as np

from model.nature import nature
from model.nurture import nurture
from model.nominal_power import nominal_power
from visualization.un_nom_plots import un_nom_plots
from utilities.reference_signal import reference_signal
from utilities.transform_functions import transform_functions
from optimization.stochastic_gradient_ascent import stochastic_gradient_ascent
from visualization.plots import plots1, plots3, plots2, pwr_nrg_plots
from utilities.lambda_variance import lambda_variance

from optimization.gradient_ascent import gradient_ascent

def run_optimization():

    #%% Calculate the controlled nominal model
    T_1, T_0 = nature()
    phi_11_small, phi_01_small, phi_10_small, phi_00_small, F_minus, F_plus, P_nom_small = nurture(T_1, T_0)
    p_avg_nom, pi_nom = nominal_power(P_nom_small)
    # un_nom_plots(P_nom)

    #% Load the reference signal
    ref = reference_signal(p_avg_nom)

    #% Create transform functions
    transform_mtx, ref_transform, ON_test = transform_functions(ref)
    plots1(ref, ref_transform)

    #%% Perform gradient ascent to find the optimal lambda
    # lambda_star, Y_exp, primal, dual, dg_nz = gradient_ascent(P_nom_small, T_1, T_0, phi_11_small, phi_01_small, phi_10_small, phi_00_small, pi_nom, transform_mtx, ref, ref_transform)
    # if ~(np.isnan(lambda_star).any()):
        # np.save(os.path.join(os.getcwd(), "misc", f"lambda_ga_{p.N}.npy"), lambda_star)    # else:
    #     print("nan")

    #%% Perform stochastic approximation to find the optimal lambda
    f_lambda, lambda_star, lmbda, Y_exp, primal, dual, dg_nz, phi_1_1_lambda, phi_0_1_lambda, phi_1_0_lambda, phi_0_0_lambda, alpha_plus = stochastic_gradient_ascent(P_nom_small, T_1, T_0, phi_11_small, phi_01_small, phi_10_small, phi_00_small, pi_nom, transform_mtx, ref, ref_transform)
    lambda_variance(P_nom_small, T_1, T_0, phi_11_small, phi_01_small, phi_10_small, phi_00_small, pi_nom, transform_mtx, ref, ref_transform)
    np.save(os.path.join(os.getcwd(), "misc", f"lambda_sa_{p.N}.npy"), lambda_star)
    plots3(f_lambda, lmbda, alpha_plus)

    #%% Plots
    pwr_nrg_plots(Y_exp,ref,ref_transform)
    plots2(lambda_star, primal, dual, dg_nz)

    toc = time.perf_counter()
    print(f"{(toc - tic)/60:0.2f} minutes")

if __name__ == "__main__":
    run_optimization()