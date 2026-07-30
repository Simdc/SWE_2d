import os
import sys
import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from solver.numerics import NumericalSetup
from solver.fft_numerics import FFTNumericalSetup

Lx, Ly = 10.0, 10.0
Nx, Ny = 100, 100
x = np.linspace(0, Lx, Nx, endpoint=False)
y = np.linspace(-Ly / 2, Ly / 2, Ny, endpoint=False)
X, Y = np.meshgrid(x, y)
b = 0.6 * np.exp(-(((X - 5.0) ** 2 + Y ** 2) / (2 * 0.8 ** 2)))
h0 = np.maximum(1.0 - b, 0.05)
u0 = 0.15 * np.ones_like(X)
v0 = np.zeros_like(X)

h_solver = NumericalSetup(Nx=Nx, Ny=Ny, Lx=Lx, Ly=Ly, numerical_method='hll_fv', timestepping_method='rk4')
h_solver.set_initial_state(u0, v0, h0, b)
h_solver.set_output_params(t_end=0.5, snapshots_requested=5, dt_method='cfl', cfl_value=0.2, save_filepath='testcase/output_data/tmp_hll.npz')
h_solver.run()

f_solver = FFTNumericalSetup(Nx=Nx, Ny=Ny, Lx=Lx, Ly=Ly, timestepping_method='rk4')
f_solver.set_initial_state(u0, v0, h0, b)
f_solver.set_output_params(t_end=0.5, snapshots_requested=5, dt_method='cfl', cfl_value=0.2, save_filepath='testcase/output_data/tmp_fft.npz')
f_solver.run()

h_data = np.load('testcase/output_data/tmp_hll.npz')
f_data = np.load('testcase/output_data/tmp_fft.npz')
for idx in [0, 2, 4]:
    hll = h_data['h_history'][idx] + h_data['b']
    fft = f_data['h_history'][idx] + f_data['b']
    diff = np.abs(hll - fft)
    print('idx', idx, 'max', diff.max(), 'mean', diff.mean(), 'rms', np.sqrt((diff**2).mean()))
