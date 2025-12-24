import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


def T_ss(x, L, TL, TR):
    """
    Steady-state linear temperature profile:
        T(0,t) = TL
        T(L,t) = TR
    """
    return ((TR - TL) / L) * x + TL


def Bn(n, Tinit, TL, TR):
    """
    Fourier sine coefficients for transient solution.

    Even n:
        Bn = 2(TR - TL) / (n*pi)

    Odd n:
        Bn = 2(2*Tinit - TR - TL) / (n*pi)
    """
    if n % 2 == 0:
        return 2.0 * (TR - TL) / (n * np.pi)
    else:
        return 2.0 * (2.0 * Tinit - TR - TL) / (n * np.pi)


def T_h(x, t, k, L, n_terms, Tinit, TL, TR):
    """
    Transient solution with homogeneous BCs:
        sum Bn sin(n*pi*x/L) exp(-k*(n*pi/L)^2 * t)
    """
    x = np.asarray(x, dtype=float)
    Th = np.zeros_like(x)

    for n in range(1, n_terms + 1):
        bn = Bn(n, Tinit, TL, TR)
        Th += (
            bn
            * np.sin(n * np.pi * x / L)
            * np.exp(-k * (n * np.pi / L) ** 2 * t)
        )

    return Th


def temperature(x, t, k, L, n_terms, Tinit, TL, TR):
    """
    Full solution:
        T(x,t) = T_ss(x) + T_h(x,t)
    """
    return T_ss(x, L, TL, TR) + T_h(x, t, k, L, n_terms, Tinit, TL, TR)


def average_temperature(t, k, L, n_terms, Tinit, TL, TR, N=2000):
    x = np.linspace(0, L, N)
    T = temperature(x, t, k, L, n_terms, Tinit, TL, TR)
    return (1.0 / L) * np.trapezoid(T, x)


def max_temperature(t, k, L, n_terms, Tinit, TL, TR, N=2000):
    x = np.linspace(0, L, N)
    T = temperature(x, t, k, L, n_terms, Tinit, TL, TR)
    return np.max(T)


def time_to_steady_state(
    k, L, n_terms, Tinit, TL, TR,
    tol=1, t_max=1_500_000, dt=500
):
    """
    Determine when steady state is reached.

    Steady state criterion:
        max_x |T(x,t) - T_ss(x)| < tol
    """
    x = np.linspace(0, L, 50)
    T_ss_vals = T_ss(x, L, TL, TR)

    t = 0.0
    while t <= t_max:
        T_vals = temperature(x, t, k, L, n_terms, Tinit, TL, TR)
        max_diff = np.max(np.abs(T_vals - T_ss_vals))

        if max_diff < tol:
            return t, max_diff

        t += dt

    return None, None


def generate_dataset(n_samples):
    data = []

    while (len(data) < n_samples):
        L = np.random.uniform(3.0, 4.0)
        k = np.random.uniform(5e-6, 3e-5)
        TL = np.random.uniform(280, 300)
        TR = np.random.uniform(300, 325)
        Tinit = np.random.uniform(TL, TR)
        tol = np.random.uniform(0.5, 2.0)

        t_ss, _ = time_to_steady_state(
            k=k,
            L=L,
            n_terms=500,
            Tinit=Tinit,
            TL=TL,
            TR=TR,
            tol=tol,
            dt=500
        )

        if t_ss is not None:
            data.append([L, k, TL, TR, Tinit, tol, t_ss])

    columns = ["L", "k", "TL", "TR", "Tinit", "tol", "t_ss"]
    return pd.DataFrame(data, columns=columns)


if __name__ == "__main__":

    L = 3.8
    k = 3.5e-5
    TL = 281
    TR = 320
    Tinit = 300
    n_terms = 1000

    t_ss, diff = time_to_steady_state(
        k=k,
        L=L,
        n_terms=n_terms,
        Tinit=Tinit,
        TL=TL,
        TR=TR,
        tol=1,
        dt=500
    )

    if t_ss is not None:
        print(f"Steady state reached at t ≈ {t_ss:.0f} s")
        print(f"Max deviation from steady state: {diff:.4f} °C")
    else:
        print("Steady state not reached within the simulated time.")

    print("Generating dataset...")
    df = generate_dataset(3000)
    df.to_csv("steady_state_data.csv", index=False)
    print("Saved steady_state_data.csv")
    print(df.head())

    x_vals = np.linspace(0, L, 400)

    times = [0, (t_ss / 4), (t_ss / 2), (t_ss * 0.75), t_ss]

    plt.figure()

    for t in times:
        T_vals = temperature(x_vals, t, k, L, n_terms, Tinit, TL, TR)
        plt.plot(x_vals, T_vals, label=f"t = {t} s")

    plt.plot(
        x_vals,
        T_ss(x_vals, L, TL, TR),
        "k--",
        linewidth=2,
        label="Steady state"
    )

    plt.xlabel("x")
    plt.ylabel("Temperature T(x,t)")
    plt.title("Temperature Profiles at Different Times")
    plt.legend()
    plt.grid(True)

    plt.show()
