import numpy as np
from scipy.optimize import minimize

# 1. Definição das funções de receita para os 4 cenários
def receitas_cenarios(x):
    p1, p2 = x[0], x[1] 
    
    # Fórmulas de receita extraídas do enunciado
    R1 = p1 * (50 - 0.2*p1 + 0.1*p2) + p2 * (40 + 0.1*p1 - 0.2*p2)
    R2 = p1 * (55 - 0.2*p1 + 0.1*p2) + p2 * (45 + 0.1*p1 - 0.2*p2)
    R3 = p1 * (45 - 0.2*p1 + 0.1*p2) + p2 * (35 + 0.1*p1 - 0.2*p2)
    R4 = p1 * (60 - 0.2*p1 + 0.1*p2) + p2 * (50 + 0.1*p1 - 0.2*p2)
    
    return np.array([R1, R2, R3, R4])

# 2. Definição da Função-Objetivo (Minimax)
def funcao_objetivo_minimax(x):
    # Calcula as receitas para os 4 cenários com os preços testados
    receitas = receitas_cenarios(x)
    
    # Meta de receita estipulada
    META = 3000.0  
    
    # Calcula o desvio absoluto de cada cenário em relação à meta
    desvios_absolutos = np.abs(receitas - META)
    
    # Extrai o PIOR caso (o desvio máximo)
    max_desvio = np.max(desvios_absolutos)
    
    return max_desvio

# 3. Ponto Inicial (Chute inicial sugerido no PDF)
x0 = np.array([50.0, 50.0]) 

# 4. Chamada do Otimizador usando o método Nelder-Mead
resultado_minimax = minimize(
    fun=funcao_objetivo_minimax, 
    x0=x0, 
    method='Nelder-Mead',
    options={'disp': True, 'maxiter': 2000}
)

# 5. Extração e Exibição dos Resultados
print("\n--- Resultados da Otimização: Problema 3 (Nelder-Mead) ---")
print(f"Status da Convergência: {resultado_minimax.success}")
print(f"Desvio máximo mínimo alcançado: R$ {resultado_minimax.fun:.2f}")
print(f"Preços ótimos encontrados:")
print(f"  p1: R$ {resultado_minimax.x[0]:.2f}")
print(f"  p2: R$ {resultado_minimax.x[1]:.2f}")
print(f"Receitas geradas nestes preços:")
receitas_finais = receitas_cenarios(resultado_minimax.x)
for i, rec in enumerate(receitas_finais, 1):
    print(f"  Cenário {i}: R$ {rec:.2f}")
print(f"Número de iterações: {resultado_minimax.nit}")
print(f"Número de avaliações da função: {resultado_minimax.nfev}")