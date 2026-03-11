import numpy as np

# Crear vectores
v1 = np.array([3, 4])
v2 = np.array([1, -2])
v3 = np.array([5, 12])

# Operaciones básicas
print('Suma:', v1 + v2)
print('Resta:', v1 - v2)
print('Escalar x3:', v1 * 3)

# Producto punto
dot = np.dot(v1, v2)
print('Producto punto:', dot)

# Norma (magnitud)
norma_v1 = np.linalg.norm(v1)
print('Norma de v1:', norma_v1)
print('Verificación manual:', np.sqrt(3**2 + 4**2))

# Norma de v3
norma_v3 = np.linalg.norm(v3)
print('Norma de v3:', norma_v3)
print('Verificación manual:', np.sqrt(5**2 +12**2))