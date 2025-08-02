"""
This file contains most of the simulation parameters
"""

import os
import numpy as np


#%% Temporal Parameters - Our model uses units of hours
# time horizon in hours
thz = 12

# control time step in minutes
delta_m = 10

# control time step in hours
delta = delta_m/60

# Number of control time steps, use a power of 2 for Haar wavelets
K = int(thz/delta)

# Total number of transform functions (N/2 tracking + N/2 ramping)
# Typically N/2 << K
# N_track is odd for fourier, N_track = K for degenerate
N_track = K
N_ramp = N_track

# Apply ramping penalty? 0 or 1
ramp = 0

if ramp == 1:
    N = int(N_track + N_ramp)
else:
    N = int(N_track)


#%% Standard ODE parameters for a Refrigerator
# from J. Mathieu's dissertation, pg. 86

load_name = 'Refrigerators'
# num_loads = 2e3
num_loads = 1e4

# kW (negative for heating loads)
p_rated = 0.2

# Celsius
setpoint = 0
db = 2
t_amb = 20
t_min = setpoint - db/2
t_max = setpoint + db/2

# Thermal Capacitance, kWh/Celsius
c_th = 0.6

# Coefficient of performance
cop = 2

# Thermal Resistance, Celsius/kW
r_th = 100
# for symmetric load
# x = t_min - t_amb
# y = t_max - t_amb
# r_th_symm = (x*x - y*y) / (cop * p_rated*(y-x))

# Average power from ODE
p_phys = (t_amb - setpoint) / (cop * r_th)
p_avg_phys = np.abs(p_phys)

# Power and energy limits, Hao et al use db/2
a_th = 1 / (r_th*c_th)
b_th = cop / c_th
n_plus = num_loads*p_rated
n_minus = 0
# c_plus = min(num_loads*(db/2)/b_th, num_loads*(p_rated-avg_power)/a_th)
# c_minus = min(num_loads*(db/2)/b_th, num_loads*avg_power/a_th)
c_plus = num_loads*(db/2)/b_th

# For triggered sampling
# minutes
T_minus = -r_th * c_th * np.log((t_min - t_amb + r_th*cop*p_rated) / (t_max - t_amb + r_th*cop*p_rated)) * 60
T_plus = -r_th * c_th * np.log((t_max - t_amb) / (t_min - t_amb)) * 60
  
# number of temp bins
# bins = np.int(np.floor(T_plus / delta_m))
bins = int(np.floor(T_plus / delta_m))

theta_vec = np.linspace(setpoint-db/2, setpoint + db/2, bins)


#%% CDF Parameters

theta_low = -0.95
theta_high = 0.95
rho = 0.05
eta = 1.5


#%% Algorithmic parameters

# Choose ref signal: duck, duck_June1, sine, step, sine_step, triangle
# ref_choice = 'step'
ref_choice = 'sine'

# Choose transform type: gauss, fl_gauss, haar, fourier, degenerate
transform_choice = 'degenerate'

# Tracking cost coefficient
kappa_t = np.repeat(2e4, N_track)
# Ramping cost coefficient
kappa_r = np.repeat(1e0*kappa_t[0], N_ramp)

if ramp == 1:
    kappa = np.r_[kappa_t, kappa_r]
else:
    kappa = kappa_t    

kappa_inv = np.reciprocal(kappa)

# Initialize the Lagrange multiplier, lambda, for gradient ascent
try:
    lambda_ga = np.load(os.path.join(os.getcwd(), "misc", f"lambda_ga_{N}.npy"))
    print('Loading lambda_ga_{:d}.npy'.format(N))
except:
    print('No stored lambda_ga, initializing with ones')
    lambda_ga = np.ones(N)

# Initialize the Lagrange multiplier, lambda, for stoch approx
try:
    lambda_sa = np.load(os.path.join(os.getcwd(), "misc", f"lambda_sa_{N}.npy"))
    print('Loading lambda_sa_{:d}.npy'.format(N))
except:
    print('No stored lambda_sa, initializing with ones')
    lambda_sa = np.ones(N)

# Initialize the Lagrange multiplier, lambda, for proximal iteration
# try:
#     lambda_inner_prox = np.load('lambda_prox_{:d}.npy'.format(N))
#     print('Loading lambda_prox_{:d}.npy'.format(N))
# except:
#     print('No stored lambda_prox, initializing with ones')
#     lambda_inner_prox = np.ones(N)

# lambda_outer_prox = lambda_inner_prox

# # proximal operator parameter (Parikh calls it lambda)
pop = 100
# pop = 0.075

# # Step size
ss = 50

# # Approx max abs Lambda, for Lipschitz constant
lambda_max = 5

# Duality gap tolerance
dg_tol = 4e-1

# inner loop tolerance = grad_phi * iltr
iltr = 5e-2
