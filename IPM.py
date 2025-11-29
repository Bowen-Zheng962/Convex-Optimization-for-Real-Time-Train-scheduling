import matplotlib.pyplot as plt
from model import *

def barrier_grad(d, mu):
    grad = np.zeros_like(d)
    for i in range(1,M):
        margin = d[i] - d[i-1] - h0
        grad[i] += mu / margin
        grad[i-1] -= mu / margin
    return grad

def solve_IPM(max_iter=30):
    d = np.zeros((M,N)) + np.linspace(0,1200,M).reshape(M,1)
    history = []
    mu = 3
    beta = 0.7

    for k in range(max_iter):
        f = compute_objective(d)
        history.append(f)

        g = numerical_grad(d)
        g += barrier_grad(d, mu)

        d -= 0.00005 * g

        for i in range(1,M):
            d[i] = np.maximum(d[i], d[i-1] + h0)

        mu *= beta

    return d, history


if __name__ == "__main__":
    d_opt, hist = solve_IPM()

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
    plt.title("Interior-Point Method")
    plt.xlabel("Iter")
    plt.ylabel("Objective")
    plt.grid(True)
    plt.savefig("IPM_convergence.png")
    plt.show()