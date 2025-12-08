# Transit Schedule Optimization

This project implements four convex optimization algorithms to optimize transit departure schedules and minimize total travel time for passengers.

## Project Overview

The project solves a transit scheduling optimization problem using different convex optimization methods. Each algorithm is implemented in a separate module and can be compared in terms of convergence speed, solution quality, and computational efficiency.

## Files

### Core Files

- **`model.py`** - Core problem definition and utility functions
  - Problem parameters (M stations, N routes)
  - Objective function computation
  - Numerical gradient calculation
  - Passenger flow and dwell time computation
  - Running time calculation and result display

### Algorithm Implementations

- **`GD.py`** - Gradient Descent Method
  - Basic gradient descent with constant learning rate
  - Parameters: `max_iter=60`, `lr=5e-5`
  - Simplest optimization approach
  - Straightforward implementation with constraint handling

- **`Newton.py`** - Newton's Method
  - Second-order optimization using Hessian approximation
  - Parameters: `max_iter=25`
  - Faster convergence compared to gradient descent
  - Uses identity matrix scaled approximation for Hessian

- **`IPM.py`** - Interior Point Method
  - Constrained optimization with barrier functions
  - Parameters: `max_iter=30`, penalty decay `beta=0.7`
  - Handles constraints through logarithmic barrier functions
  - Automatically reduces penalty parameter during iterations

- **`ADMM.py`** - Alternating Direction Method of Multipliers
  - Distributed optimization approach
  - Parameters: `max_iter=50`, `rho=0.01`
  - Uses augmented Lagrangian framework
  - Separates problem into simpler subproblems

## Problem Formulation

### Decision Variables
- **d(m,n)**: Departure time at station m for route n (seconds)

### Objective
Minimize total passenger travel time subject to:
- Headway constraints: `d[i] ≥ d[i-1] + h₀` (minimum spacing between consecutive vehicles)
- Boundary constraints: `0 ≤ d ≤ 1200` (daily time window)

### Network Structure
- **13 Stations**: ADM, EXH, HUH, MKK, KOT, TAW, SHT, FOT, UNI, TPM, TAW, FAN, SHS
- **12 Segments**: ADM→EXH, EXH→HUH, HUH→MKK, MKK→KOT, KOT→TAW, TAW→SHT, SHT→FOT, FOT→UNI, UNI→TPM, TPM→TAW, TAW→FAN, FAN→SHS

## Usage

### Running Individual Algorithms

Each algorithm can be run independently:

```bash
python GD.py          # Gradient Descent
python Newton.py      # Newton's Method
python IPM.py         # Interior Point Method
python ADMM.py        # ADMM
```

### Output

Each algorithm produces:

1. **Optimization Results**
   - 2.1 Departure times d(s)
   - 2.2 Arrival times δ(s)
   - 2.3 Running times r(s)

2. **Convergence Plots**
   - `GD_convergence.png` - Gradient Descent convergence curve
   - `Newton_convergence.png` - Newton's Method convergence curve
   - `IPM_convergence.png` - Interior Point Method convergence curve
   - `ADMM_convergence.png` - ADMM convergence curve

## Algorithm Comparison

| Algorithm | Iterations | Convergence Speed | Robustness | Complexity |
|-----------|-----------|-------------------|-----------|-----------|
| Gradient Descent | 60 | Slow | High | O(n) |
| Newton's Method | 25 | Fast | Medium | O(n³) |
| Interior Point | 30 | Medium | High | O(n²) |
| ADMM | 50 | Fast | High | O(n) |


## Dependencies

```
numpy          - Numerical computations
matplotlib     - Visualization and plotting
```

## Installation

1. Ensure Python 3.7+ is installed
2. Install required packages:
```bash
pip install numpy matplotlib
```

3. Place all files in the same directory
4. Run any algorithm script


## References

- Boyd, S., & Vandenberghe, L. (2004). Convex Optimization
- Nesterov, Y. (2004). Introductory Lectures on Convex Optimization
- Boyd, S., Parikh, N., Chu, E., Peleato, B., & Eckstein, J. (2011). Distributed optimization and statistical learning via the alternating direction method of multipliers
