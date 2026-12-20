import numpy as np, networkx as nx
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

def rhs(t, th, A, K): # RHS of Kuramoto model
    s, c = np.sin(th), np.cos(th)
    return K * (c * (A @ s) - s * (A @ c))   # = K * sum_j A_ij sin(th_j - th_i)

def decay_rate(G, K=1.0, eps=1e-2, seed=0):
    A = nx.to_numpy_array(G) # adjacency matrix
    L = np.diag(A.sum(1)) - A # laplacian
    lam = np.linalg.eigvalsh(L) # eigenvalues sorted ascending
    th0 = eps * np.random.default_rng(seed).uniform(-1, 1, len(A)) # initial perturbation phi(0)
    T = 20 / (K * lam[1])                     # long enough to decay ~13 orders
    sol = solve_ivp(rhs, (0, T), th0, args=(A, K), method="DOP853",
                    rtol=1e-10, atol=1e-12, dense_output=True)
    t = np.linspace(0, T, 2000) # evaluate solution at 2000 evenly spaced times
    th = sol.sol(t)
    d = np.linalg.norm(th - th.mean(0), axis=0) # the norm difference
    mask = (d < 1e-5) & (d > 1e-9)
    assert mask.sum() > 20, "fit window too short - check T or the bounds"
    slope = np.polyfit(t[mask], np.log(d[mask]), 1)[0]
    return K * lam[1], -slope, t, d, A, L, th0 # return the predicted rate Klamba_2, measured rate, and t, d for plotting later

graphs = {"complete": nx.complete_graph(20), "cycle": nx.cycle_graph(20),
                "path": nx.path_graph(20), "star": nx.star_graph(19), 
                "rand": nx.connected_watts_strogatz_graph(20, 4, 0.3, seed=0),
                "dumbell": nx.barbell_graph(10, 0)}
predictions, measured = [], []

for name, G in {"complete": nx.complete_graph(20), "cycle": nx.cycle_graph(20),
                "path": nx.path_graph(20), "star": nx.star_graph(19), 
                "rand": nx.connected_watts_strogatz_graph(20, 4, 0.3, seed=0),
                "dumbell": nx.barbell_graph(10, 0)
                }.items():
    pred, meas, *_ = decay_rate(G)
    print(f"{name:9s} predicted {pred:.5f}  measured {meas:.5f}   error {abs(pred-meas):.5f}")
    predictions.append(pred)
    measured.append(meas)
    plt.loglog(pred, meas, "o", label=name)

# dashed y = x line: points on it have measured = predicted
lims = [min(predictions + measured) / 2, max(predictions + measured) * 2]
plt.plot(lims, lims, "k--", linewidth=1, label="measured = predicted")
plt.legend()

K = 1.0 # coupling strength used in the plots below
fig, axes = plt.subplots(2, 3, figsize=(12, 7))

for ax, (name, G) in zip(axes.flat, graphs.items()):
    pred, meas, t, d, A, L, th0 = decay_rate(G, K)
    ax.semilogy(t, d, label="simulation")
    # reference line with the predicted slope, anchored partway through the decay
    #i = np.argmax(d < 1e-3 * d[0])
    #ax.semilogy(t, d[i] * np.exp(-pred * (t - t[i])), "k--", label=r"slope $-K\lambda_2$")
    lam, V = np.linalg.eigh(L)          # eigenvalues and orthonormal eigenvectors
    c = V.T @ th0                       # c_k = v_k^T phi(0)
    d_lin = np.sqrt(((c[1:, None] * np.exp(-K * lam[1:, None] * t))**2).sum(0))
    ax.semilogy(t, d_lin, "k--", label="linear theory")
    ax.set_title(name)
    ax.set_xlabel("t")
    ax.set_ylabel(r"$\|\phi - \bar{\phi}\|$")
    ax.set_ylim(d[0] * 1e-12, d[0] * 10)
    ax.legend()

plt.tight_layout()
plt.show()