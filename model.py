import numpy as np

# =========================================================
# PARAMETERS
# =========================================================

N = 13      # stations
M = 5       # trains

lambda_j = np.array([7,1,3,2,5,3,4,1,3,3,2,2,0])
rho_j     = np.array([0,0.02,0.12,0.07,0.20,0.08,0.10,0.03,0.07,0.09,0.05,0.06,1])

h0 = 90

alpha1, alpha2, alpha3 = 4.002, 0.047, 0.051

r_min, r_max = 90, 330
dwell_min, dwell_max = 8, 45

dist = np.array([1505,3281,3281,1949,4169,1505,1838,2837,6167,1505,5612,1727,0])

acc = 1
dec = 1
vmax = 22.2


# =========================================================
# MODEL FUNCTIONS
# =========================================================

def compute_running_time(dist):
    r = np.zeros((M,N))
    for i in range(M):
        for j in range(N-1):
            sj = dist[j]
            r[i,j] = sj/vmax + vmax/(2*acc) - vmax/(2*dec)
    return np.clip(r, r_min, r_max)


def compute_passenger_flow(d):
    n = np.zeros((M,N))
    for i in range(M):
        for j in range(1, N):
            prev = n[i,j-1]
            prev_dep = d[i-1,j] if i>0 else d[i,j]
            wait = lambda_j[j] * (d[i,j] - prev_dep)
            n[i,j] = prev*(1-rho_j[j]) + wait
    return n


def compute_dwell_times(d, n):
    delta = np.zeros((M,N))
    for i in range(M):
        for j in range(N):
            prev_dep = d[i-1,j] if i>0 else d[i,j]
            n_wait = lambda_j[j] * (d[i,j] - prev_dep)
            delta[i,j] = alpha1 + alpha2*n[i,j-1]*rho_j[j] + alpha3*n_wait
    return np.clip(delta, dwell_min, dwell_max)


def compute_objective(d):
    r = compute_running_time(dist)
    n = compute_passenger_flow(d)
    delta = compute_dwell_times(d, n)

    f = 0
    for i in range(M):
        for j in range(N-1):
            prev_dep = d[i-1,j] if i>0 else d[i,j]
            wait = 0.5 * lambda_j[j] * (d[i,j] - prev_dep)**2
            onboard = n[i,j]*r[i,j] + n[i,j]*(1-rho_j[j+1]) * delta[i,j+1]
            f += wait + onboard
    return f


# 数值梯度
def numerical_grad(d, eps=1e-4):
    g = np.zeros_like(d)
    for i in range(M):
        for j in range(N):
            old = d[i,j]

            d[i,j] = old + eps
            f1 = compute_objective(d)

            d[i,j] = old - eps
            f2 = compute_objective(d)

            d[i,j] = old
            g[i,j] = (f1 - f2) / (2*eps)

    return g


# ASCII 表格输出工具
def print_table(title, header, data, row_prefix="Train"):
    print("\n" + title)
    print("-" * len(title))

    header_line = "Train \\ Station | " + " | ".join(header)
    print(header_line)
    print("-" * len(header_line))

    for i, row in enumerate(data):
        values = " | ".join(f"{int(v):4d}" for v in row)
        print(f"{row_prefix} {i+1:<2d}:     {values}")