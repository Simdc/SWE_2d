# Architecture Overview

## Purpose
This project simulates 2D shallow-water flow over complex topography and produces visualization outputs such as vorticity maps, streamlines, and water-stage snapshots.

## High-Level Workflow
1. The main script in run.py creates initial conditions, initializes the numerical solver, and launches the simulation.
2. The solver advances the flow state over time using a time-integration loop and a shallow-water RHS implementation.
3. Snapshot data is saved to an NPZ archive by the I/O layer.
4. Plotting modules read the saved data and generate static images or animations.

## Component Layout

### Entry Points
- run.py
  - Main workflow orchestrator.
  - Builds the initial state, configures the solver, runs the simulation, and calls plotting utilities.

- topo.py
  - Generates synthetic bathymetry/topography fields, including twin Gaussian mountain configurations.

- v.py, video.py, vorticity_animation.py
  - Independent utilities for generating animations from saved simulation outputs.

### Solver Package
- solver/numerics.py
  - Main numerical controller.
  - Defines the grid, state arrays, CFL-based time stepping, and RK4 integration loop.
  - Uses a conservative state vector of the form $[h, hu, hv]$.

- solver/physics.py
  - Implements the shallow-water right-hand side.
  - Computes flux divergences and bed-slope source terms.
  - Supports an HLL finite-volume formulation for the conservative system.

- solver/io_manager.py
  - Handles snapshot storage and output serialization.
  - Saves velocity, water depth, topography, and precomputed vorticity history to disk in compressed NPZ format.

### Plotting Package
- plotting/elevation_plots.py
  - Produces 2D and 3D water-stage plots from saved snapshots.

- plotting/stream_plots.py
  - Generates streamline-based visualizations, including co-moving frame plots.

- plotting/vorticity_plots.py
  - Produces heatmaps, contour plots, and related vorticity-based visual outputs.

## Data Flow
1. Initial fields for velocity and water depth are defined from the chosen topography.
2. The solver updates the state arrays in time.
3. Each requested snapshot is stored in memory and then written to an NPZ file.
4. Visualization scripts load the NPZ archive and render the requested figures or animations.

## Key Numerical Model
The simulation solves a 2D shallow-water system on a regular Cartesian grid. The conservative variables are:
- $h$: water depth
- $hu$: discharge in the x-direction
- $hv$: discharge in the y-direction

The solver uses:
- RK4 time integration
- CFL-based adaptive time stepping
- HLL fluxes for the finite-volume update
- Bed topography source terms to represent terrain forcing

## Extension Points
- Change the initial conditions inside run.py.
- Adjust grid resolution, end time, or CFL number in the solver setup.
- Add new diagnostics by extending the I/O manager or plotting modules.
- Swap or compare different numerical methods by modifying the solver configuration.
