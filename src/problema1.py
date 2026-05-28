import numpy as np
from scipy.optimize import minimize

M = np.array([
    [1, 0, 1],
    [0, 1, 0],
    [0, 0, 1]
])

K = np.array([
    [2, -1, 0],
    [-1, 2, -1],
    [0, -1, 1]
])

def rayleigh_quotient(x):
    numerator = np.dot(x.T, np.dot(K, x))
    denominator = np.dot(x.T, np.dot(M, x))

    return numerator / denominator

x0 = np.array([
    1.0, 1.0, 1.0
])

solucao = minimize(rayleigh_quotient, x0, method='BFGS')

print("--- Resultados da Otimização: Problema 1 ---")
print(f"Status da Convergência: {solucao.success}")
print(f"Valor mínimo da função (w_1^2): {solucao.fun:.6f}")
print(f"Frequência natural fundamental (w_1): {np.sqrt(solucao.fun):.6f} rad/s")
print(f"Vetor de deslocamentos ótimo (x*): {solucao.x}")
print(f"Número de iterações: {solucao.nit}")
print(f"Número de avaliações da função: {solucao.nfev}")