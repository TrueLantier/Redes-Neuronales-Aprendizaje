import numpy as np


class Perceptron:

    def __init__(self, n_inputs, n_outputs=1, max_epochs=100, seed=42):

        # Inicialización aleatoria
        rng = np.random.default_rng(seed)

        self.W = rng.uniform(-1, 1, (n_outputs, n_inputs))
        self.b = rng.uniform(-1, 1, n_outputs)

        self.max_epochs = max_epochs

        self.errors_per_epoch = []


    # Función de activación
    @staticmethod
    def hardlim(n):
        return (n >= 0).astype(int)


    # Entrenamiento
    def fit(self, X, y):

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)

        if X.ndim == 1:
            X = X.reshape(1, -1)

        if y.ndim == 0:
            y = y.reshape(1, 1)
        elif y.ndim == 1:
            y = y.reshape(-1, 1)

        if X.ndim != 2 or y.ndim != 2 or X.shape[0] != y.shape[0]:
            raise ValueError("Datos de entrenamiento incorrectos.")

        if X.shape[1] != self.W.shape[1]:
            raise ValueError("Cantidad de entradas incorrecta.")

        if y.shape[1] != self.W.shape[0]:
            raise ValueError("Cantidad de salidas incorrecta.")

        if not np.isin(y, [0, 1]).all():
            raise ValueError("Los objetivos deben ser 0 o 1.")

        self.errors_per_epoch = []

        for epoch in range(self.max_epochs):

            errors = 0

            for p, t in zip(X, y):

                # Calcular salida
                a = self.hardlim(self.W @ p + self.b)

                # Calcular error
                e = t - a

                if np.any(e != 0):
                    errors += 1

                # Actualizar pesos y sesgo
                self.W += np.outer(e, p)
                self.b += e

            self.errors_per_epoch.append(errors)

            # Si no hubo errores, terminamos
            if errors == 0:
                break

        self.epochs_used = len(self.errors_per_epoch)
        self.converged = self.errors_per_epoch[-1] == 0

        return self


    # Predicción
    def predict(self, X):

        X = np.asarray(X, dtype=float)

        if X.ndim == 1:
            X = X.reshape(1, -1)

        if X.shape[1] != self.W.shape[1]:
            raise ValueError("Cantidad de entradas incorrecta.")

        outputs = self.hardlim(X @ self.W.T + self.b)

        if self.W.shape[0] == 1:
            return outputs.ravel()

        return outputs
