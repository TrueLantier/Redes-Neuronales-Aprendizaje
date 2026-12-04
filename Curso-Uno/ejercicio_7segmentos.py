# Ejercicio: reconocer numeros (display de 7 segmentos) con una neurona perceptron.
# Cambia la variable OBJETIVO para entrenar con otra matriz de resultados.

from perceptron_puro import entrenar, salida
# from perceptron_numpy import entrenar, salida   # <- descomenta para usar la version NumPy

# Entradas: segmentos a, b, c, d, e, f, g para los digitos 0..9
P = [
    [1, 1, 1, 1, 1, 1, 0],  # 0
    [0, 1, 1, 0, 0, 0, 0],  # 1
    [1, 1, 0, 1, 1, 0, 1],  # 2
    [1, 1, 1, 1, 0, 0, 1],  # 3
    [0, 1, 1, 0, 0, 1, 1],  # 4
    [1, 0, 1, 1, 0, 1, 1],  # 5
    [1, 0, 1, 1, 1, 1, 1],  # 6
    [1, 1, 1, 0, 0, 0, 0],  # 7
    [1, 1, 1, 1, 1, 1, 1],  # 8
    [1, 1, 1, 1, 0, 1, 1],  # 9
]

# Salidas deseadas (una por digito)
TARGETS = {
    "pares":      [1, 0, 1, 0, 1, 0, 1, 0, 1, 0],
    "mayores_a_5": [0, 0, 0, 0, 0, 0, 1, 1, 1, 1],
    "primos":     [0, 0, 1, 1, 0, 1, 0, 1, 0, 0],
}

OBJETIVO = "pares"   # <- cambia aqui: "pares", "mayores_a_5" o "primos"

T = TARGETS[OBJETIVO]
W, b = entrenar(P, T, epocas=1000)

print("Objetivo:", OBJETIVO)
print("W =", W)
print("b =", b)
aciertos = 0
for digito, (p, t) in enumerate(zip(P, T)):
    a = salida(W, b, p)
    aciertos += (a == t)
    print(f"digito {digito}: esperado {t}, obtenido {a}")
print(f"Aciertos: {aciertos}/{len(P)}")
