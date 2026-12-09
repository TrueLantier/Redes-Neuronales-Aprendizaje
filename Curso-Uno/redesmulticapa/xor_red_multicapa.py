"""Entrenamiento de una red neuronal multicapa 2-2-1 para aprender XOR.

Requisitos:
    pip install numpy

La red usa tanh en la capa oculta y en la capa de salida, y entrena
mediante descenso del gradiente por lotes (batch gradient descent).
"""

import numpy as np


# ---------------------------------------------------------------------------
# 1. Datos de entrenamiento
# ---------------------------------------------------------------------------
# Cada fila es una observacion: [p1, p2].
X = np.array(
    [
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0],
    ]
)

# XOR codificado con -1 y +1 para que coincida con la salida de tanh.
Y = np.array([[-1.0], [1.0], [1.0], [-1.0]])


# ---------------------------------------------------------------------------
# 2. Propagacion hacia delante (forward propagation)
# ---------------------------------------------------------------------------
def forward(X, W1, b1, W2, b2):
    """Calcula las activaciones de las dos capas para un lote de entradas."""
    # Capa oculta: Z1 y A1 tienen forma (numero_de_ejemplos, 2).
    Z1 = X @ W1.T + b1
    A1 = np.tanh(Z1)

    # Capa de salida: Z2 y A2 tienen forma (numero_de_ejemplos, 1).
    Z2 = A1 @ W2.T + b2
    A2 = np.tanh(Z2)

    return Z1, A1, Z2, A2


def calculate_loss(predictions, targets):
    """Funcion de coste: L = (1 / 2m) * suma((prediccion - objetivo)^2)."""
    return 0.5 * np.mean((predictions - targets) ** 2)


# ---------------------------------------------------------------------------
# 3. Entrenamiento: propagacion hacia delante + retropropagacion
# ---------------------------------------------------------------------------
def train(seed=42, learning_rate=0.1, max_epochs=50_000, target_loss=1e-4):
    rng = np.random.default_rng(seed)

    # Arquitectura elegida: 2 entradas -> 2 neuronas ocultas -> 1 salida.
    # W1: (2, 2); b1: (1, 2); W2: (1, 2); b2: (1, 1).
    # Inicializacion Glorot/Xavier, apropiada como punto de partida para tanh.
    limit1 = np.sqrt(6.0 / (2 + 2))
    W1 = rng.uniform(-limit1, limit1, size=(2, 2))
    b1 = np.zeros((1, 2))

    limit2 = np.sqrt(6.0 / (2 + 1))
    W2 = rng.uniform(-limit2, limit2, size=(1, 2))
    b2 = np.zeros((1, 1))

    m = X.shape[0]  # Numero de ejemplos: 4.

    for epoch in range(1, max_epochs + 1):
        # ----- A. Forward: calculamos las predicciones actuales -----
        Z1, A1, Z2, A2 = forward(X, W1, b1, W2, b2)
        loss = calculate_loss(A2, Y)

        # Parada temprana si el error ya es suficientemente pequeno.
        if loss <= target_loss:
            break

        # ----- B. Backward: derivadas en la capa de salida -----
        # dL/dZ2 = (dL/dA2) * (dA2/dZ2).
        # Como tanh'(z) = 1 - tanh(z)^2, usamos 1 - A2^2.
        # Dividimos entre m porque la funcion de coste promedia los ejemplos.
        dZ2 = (A2 - Y) * (1.0 - A2**2) / m

        # Gradientes de los pesos y sesgo de la capa de salida.
        dW2 = dZ2.T @ A1
        db2 = np.sum(dZ2, axis=0, keepdims=True)

        # ----- C. Backward: propagamos el error a la capa oculta -----
        # La influencia de la salida sobre A1 pasa por los pesos W2.
        dA1 = dZ2 @ W2
        dZ1 = dA1 * (1.0 - A1**2)

        # Gradientes de los pesos y sesgos de la capa oculta.
        dW1 = dZ1.T @ X
        db1 = np.sum(dZ1, axis=0, keepdims=True)

        # ----- D. Actualizacion de parametros: descenso del gradiente -----
        W2 -= learning_rate * dW2
        b2 -= learning_rate * db2
        W1 -= learning_rate * dW1
        b1 -= learning_rate * db1

    # Recalculamos con los parametros finales para informar el resultado real.
    _, _, _, predictions = forward(X, W1, b1, W2, b2)
    final_loss = calculate_loss(predictions, Y)

    parameters = (W1, b1, W2, b2)
    return parameters, epoch, final_loss, predictions


# ---------------------------------------------------------------------------
# 4. Ejecucion y comprobacion
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    (W1, b1, W2, b2), epochs, loss, predictions = train()

    # Como los objetivos son -1 y +1, el signo de la salida determina la clase.
    predicted_classes = np.where(predictions >= 0.0, 1, -1)

    print("Arquitectura: 2 entradas -> 2 neuronas ocultas -> 1 salida")
    print(f"Epocas ejecutadas: {epochs}")
    print(f"Error final (MSE con factor 1/2): {loss:.8f}\n")

    print("Resultados:")
    for entrada, objetivo, salida, clase in zip(X, Y, predictions, predicted_classes):
        print(
            f"Entrada {entrada.astype(int)} | "
            f"objetivo: {int(objetivo[0]):2d} | "
            f"salida: {salida[0]: .4f} | "
            f"clase: {int(clase[0]):2d}"
        )

    print("\nPesos y sesgos aprendidos:")
    print("W1 =\n", W1)
    print("b1 =\n", b1)
    print("W2 =\n", W2)
    print("b2 =\n", b2)
