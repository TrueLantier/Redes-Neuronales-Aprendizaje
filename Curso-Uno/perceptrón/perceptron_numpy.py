# Mismo perceptron, pero usando NumPy.
# Compara con perceptron_puro.py: desaparecen los bucles internos y las comprensiones de listas.
import numpy as np


def hardlim(n):
    return 1 if n >= 0 else 0


def salida(W, b, p):
    return hardlim(W @ p + b)                  # @ = producto matricial / punto


def entrenar(P, T, epocas=1000):
    P = np.array(P)                            # (Q, R): Q ejemplos, R entradas
    W = np.random.uniform(-1, 1, P.shape[1])   # vector de R pesos
    b = np.random.uniform(-1, 1)

    for _ in range(epocas):
        for p, t in zip(P, T):
            e = t - salida(W, b, p)
            W = W + e * p                      # una sola linea, sin recorrer elemento a elemento
            b = b + e
    return W, b
