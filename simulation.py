import numpy as np, networkx as nx
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

def kuramoto(t, th, A, K): # actual Kuramoto model; will compare linearization against this
    s, c = np.sin(th), np.cos(th)
    return K * (c * (A @ s) - s * (A @ c))   # = K * sum_j A_ij sin(th_j - th_i)

def decay_rate(G, K=1.0, eps=1e-2, seed=0):
    A = nx.to_numpy_array(G) # adjacency matrix
    L = np.diag(A.sum(1)) - A # laplacian
    lam = np.linalg.eigvalsh(L) # eigenvalues sorted ascending
    th0 = eps * np.random.default_rng(seed).uniform(-1, 1, len(A)) # initial perturbation phi(0)
    T = 30 / (K * lam[1])             
    sol = solve_ivp(kuramoto, (0, T), th0, args=(A, K), method="DOP853",
                    rtol=1e-13, atol=1e-16, dense_output=True) # numerically solve the Kuramoto model
    t = np.linspace(0, T, 2000) # evaluate solution at 2000 evenly spaced times
    th = sol.sol(t)
    d = np.linalg.norm(th - th.mean(0), axis=0) # the norm difference
    mask = (d < 1e-5) & (d > 1e-9)
    slope = np.polynomial.Polynomial.fit(t[mask], np.log(d[mask]), 1).convert().coef[1]
    return K * lam[1], -slope, t, d, A, L, th0 # return the predicted rate Klamba_2, measured rate, and t, d for plotting later


graphs = {r"$K_{20}$": nx.complete_graph(20),                 # complete
          r"$C_{20}$": nx.cycle_graph(20),                    # cycle
          r"$P_{20}$": nx.path_graph(20),                     # path
          r"$K_{1,19}$": nx.star_graph(19),                   # star
          r"$\mathrm{WS}_{20,4,0.3}$": nx.connected_watts_strogatz_graph(20, 4, 0.3, seed=0),  # Watts-Strogatz
          r"$B_{9,2}$": nx.barbell_graph(9, 2)}               # barbell
K = 1.0 # coupling strength

predictions, measured, error = [], [], []

fig1, ax1 = plt.subplots()                          # figure 1: predicted vs measured rate
fig2, axes = plt.subplots(2, 3, figsize=(12, 7))    # figure 2: decay curves
fig3, ax3 = plt.subplots(figsize=(6,3))

for ax, (name, G) in zip(axes.flat, graphs.items()):
    pred, meas, t, d, A, L, th0 = decay_rate(G, K)
    print(f"{name:22s} predicted {pred:.5f}  measured {meas:.5f}   error {abs(pred-meas):.5f}")
    predictions.append(pred)
    measured.append(meas)
    error.append(abs(pred-meas))

    # figure 1: one point per graph (compare all graphs against linearzation)
    ax1.loglog(pred, meas, "o", label=name)

    # figure 2: one panel per graph
    ax.semilogy(t, d, label="measured")
    eig, V = np.linalg.eigh(L)          # eigenvalues and orthonormal eigenvectors
    c = V.T @ th0                       # c_k = v_k^T phi(0)
    # explicitly calculate the sum of the solution from k = 2 (the linearized phase difference)
    d_lin = np.sqrt(((c[1:, None] * np.exp(-K * eig[1:, None] * t))**2).sum(0)) 
    ax.semilogy(t, d_lin, "k--", label="linearization")
    ax.set_title(name)
    ax.set_xlabel("t")
    ax.set_ylabel(r"$\|\phi - \bar{\phi}\boldsymbol{1}\|$")
    ax.set_ylim(d[0] * 1e-12, d[0] * 10)
    ax.legend()


# dashed y = x line: points on it have measured = predicted
lims = [min(predictions + measured) / 2, max(predictions + measured) * 2]
ax1.plot(lims, lims, "k--", linewidth=1, label="measured = predicted")
ax1.set_title("Predicted vs measured decay rate")
ax1.set_xlabel(r"predicted rate $K\lambda_2$")
ax1.set_ylabel("measured rate")
ax1.legend()

# figure 3: table of predicted, measured, absolute error, and relative error (|pred - meas| / pred)
rows = [[name, f"{p:.5f}", f"{m:.5f}", f"{e:.5f}", f"{e/p:.2e}"]
        for name, p, m, e in zip(graphs, predictions, measured, error)]
ax3.axis("off")
table = ax3.table(cellText=rows, colLabels=["graph", "predicted", "measured", "abs. error", "rel. error"],
                  cellLoc="center", loc="center")
table.auto_set_font_size(True)
table.scale(1, 1.4)
ax3.set_title(r"Predicted vs measured decay rate ($K\lambda_2$)", y=0.88)

fig2.suptitle("Decay of phase differences: measured vs linearization")
fig2.tight_layout()
plt.show()
