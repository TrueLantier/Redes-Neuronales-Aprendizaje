# Perceptron en Python puro (sin librerias externas).
# Implementa el algoritmo de entrenamiento de la diapositiva.
import random


def hardlim(n):
    # Escalon: 1 si n >= 0, 0 en caso contrario
    return 1 if n >= 0 else 0


def salida(W, b, p):
    # a = hardlim(W . p + b)
    n = sum(w * x for w, x in zip(W, p)) + b
    return hardlim(n)


def entrenar(P, T, epocas=500):
    # P: lista de entradas, cada una es una lista de numeros
    # T: lista de salidas deseadas (0 o 1), una por entrada
    # Inicializacion aleatoria de W y b
    W = [random.uniform(-1, 1) for _ in P[0]]
    b = random.uniform(-1, 1)

    for _ in range(epocas):                    # Desde epocas = 1 a N_epocas
        for p, t in zip(P, T):                 # Desde q = 1 a Q
            a = salida(W, b, p)                # a_q = hardlim(W p_q + b)
            e = t - a                          # e_q = t_q - a_q
            W = [w + e * x for w, x in zip(W, p)]   # W = W + e_q p_q^T
            b = b + e                          # b = b + e_q
    return W, b
