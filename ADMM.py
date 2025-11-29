import matplotlib.pyplot as plt
from model import *

def project_headway(z):
    for i in range(1,M):
        z[i] = np.maximum(z[i], z[i-1] + h0)
    return z

def solve_ADMM(max_iter=50, rho=0.01):
    d = np.zeros((M,N)) + np.linspace(0,1200,M).reshape(M,1)
    z = d.copy()
    u = np.zeros_like(d)
    history = []

    for k in range(max_iter):
        g = numerical_grad(d)
        d = z - u - g * 0.00005

        z = project_headway(d + u)
        u += d - z

        f = compute_objective(z)
        history.append(f)

    return z, history


if __name__ == "__main__":
    d_opt, hist = solve_ADMM()

    n_opt = compute_passenger_flow(d_opt)
    delta_opt = compute_dwell_times(d_opt, n_opt)
    r_opt = compute_running_time(dist)

    stations = ["ADM","EXH","HUH","MKK","KOT","TAW","SHT","FOT","UNI","TPM","TAW","FAN","SHS"]
    segments = ["ADM→EXH","EXH→HUH","HUH→MKK","MKK→KOT","KOT→TAW",
                "TAW→SHT","SHT→FOT","FOT→UNI","UNI→TPM","TPM→TAW",
                "TAW→FAN","FAN→SHS"]

    print_table("2.1 Departure time d(s)", stations, d_opt)
    print_table("2.2 Arrival time δ(s)", stations, delta_opt)
    print_table("2.3 Running time r(s)", segments, r_opt[:, :N-1])

    plt.plot(hist)
    plt.title("ADMM")
    plt.xlabel("Iter")
    plt.ylabel("Objective")
    plt.grid(True)
    plt.savefig("ADMM_convergence.png")
    plt.show()