import sys
import numpy as np
import matplotlib.pyplot as plt

def heat_solution(x,t,k,n):

    u = 0.0
    L = 4.0

    for m in range(n):
        n_odd = 2*m + 1
        fourier_Coeff =  (32 / (n_odd * np.pi))
        sinValue = np.sin(n_odd * np.pi *  x / L)
        eValue = np.exp(-k * (n_odd**2 * np.pi**2 / L**2) * t)
        u += fourier_Coeff * sinValue * eValue
    return u

if __name__ == "__main__":
    n = int(sys.argv[1])
x = 2.0
k = 100
L = 4.0

x_vals1 = np.linspace(0, L, 400)
u_vals1 = heat_solution(x_vals1, 0, k, n)
u_vals2 = heat_solution(x_vals1, 0.25, k, n)
u_vals3 = heat_solution(x_vals1, 0.75, k, n)
u_vals4 = heat_solution(x_vals1, 1, k, n)
u_vals5 = heat_solution(x_vals1, 4, k, n)


plt.plot(x_vals1, u_vals1, label="t = 0")
plt.plot(x_vals1, u_vals2, label="t = 0.25")
plt.plot(x_vals1, u_vals3, label="t = 0.75")
plt.plot(x_vals1, u_vals4, label="t = 1.0")
plt.plot(x_vals1, u_vals5, label="t = 4")

plt.xlabel("x")
plt.ylabel("u(x,t)")
plt.title("Heat equation solution at multiple times (k = 100)")
plt.legend()
plt.grid(True)

plt.show()


#temperature = heat_solution(x, k, t, n)
#print("with ",n, "trials the temperature is ", temperature)
