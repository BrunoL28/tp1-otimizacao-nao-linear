import numpy as np
from scipy.optimize import minimize

# 1. Parâmetros do sistema físico
k1 = 1000.0  # N/m
k2 = 1500.0  # N/m
k3 = 2000.0  # N/m
P = 100.0    # N

# 2. Função de Energia Potencial
def energia_potencial(x):
    x1, x2 = x[0], x[1]
    return 0.5 * k2 * (x1**2) + 0.5 * k3 * ((x2 - x1)**2) + 0.5 * k1 * (x2**2) - P * x2

# 3. Gradiente Analítico (Primeiras Derivadas)
def gradiente_potencial(x):
    x1, x2 = x[0], x[1]
    df_dx1 = (k2 + k3) * x1 - k3 * x2
    df_dx2 = -k3 * x1 + (k1 + k3) * x2 - P
    return np.array([df_dx1, df_dx2])

# 4. Matriz Hessiana Analítica (Segundas Derivadas)
def hessiana_potencial(x):
    # A Hessiana é constante independentemente de x1 e x2
    d2f_dx1x1 = k2 + k3
    d2f_dx1x2 = -k3
    d2f_dx2x1 = -k3
    d2f_dx2x2 = k1 + k3
    return np.array([
        [d2f_dx1x1, d2f_dx1x2],
        [d2f_dx2x1, d2f_dx2x2]
    ])

# 5. Ponto Inicial (Posição de repouso)
x0 = np.array([0.0, 0.0])

# 6. Chamada do Otimizador usando o Método de Newton-CG
resultado_newton = minimize(
    fun=energia_potencial, 
    x0=x0, 
    method='Newton-CG',
    jac=gradiente_potencial, # Passamos o gradiente exato
    hess=hessiana_potencial, # Passamos a Hessiana exata
    options={'disp': True}
)

# 7. Extração e Exibição dos Resultados
print("\n--- Resultados da Otimização: Problema 4 (Newton-CG) ---")
print(f"Status da Convergência: {resultado_newton.success}")
print(f"Energia Potencial Mínima (Joules): {resultado_newton.fun:.6f}")
print(f"Posição de equilíbrio alcançada (metros):")
print(f"  x1: {resultado_newton.x[0]:.6f} m")
print(f"  x2: {resultado_newton.x[1]:.6f} m")
print(f"Número de iterações: {resultado_newton.nit}")
print(f"Número de avaliações da função: {resultado_newton.nfev}")