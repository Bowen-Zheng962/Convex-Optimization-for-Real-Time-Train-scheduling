import matplotlib.pyplot as plt
from model import *

def solve_Newton(max_iter=25):
    d = np.zeros((M,N)) + np.linspace(0,1200,M).reshape(M,1)
    history = []

    for k in range(max_iter):
        f = compute_objective(d)
        history.append(f)

        g = numerical_grad(d)
        H = 0.001 * np.eye(M*N)

        step = -np.linalg.solve(H, g.reshape(-1)).reshape(M,N)
        d += 0.5 * step

        for i in range(1, M):
            d[i] = np.maximum(d[i], d[i-1] + h0)

    return d, history


if __name__ == "__main__":
    d_opt, hist = solve_Newton()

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
    plt.title("Newton Method")
    plt.xlabel("Iter")
    plt.ylabel("Objective")
    plt.grid(True)
    plt.savefig("Newton_convergence.png")
    plt.show()