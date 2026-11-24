import numpy as np

class Perceptron:
    def __init__(self, n_features, n_clases=1):
        """
        Inicialización aleatoria de W y b.
        n_features: Número de entradas (p)
        n_clases: Número de salidas (a). Por defecto 1 para clasificación binaria.
        """
        # W tiene dimensiones (n_clases, n_features)
        self.W = np.random.rand(n_clases, n_features) - 0.5 
        # b tiene dimensiones (n_clases, 1)
        self.b = np.random.rand(n_clases, 1) - 0.5
        
    def hardlim(self, n):
        """
        Función de activación escalón (hardlim).
        Retorna 1 si n >= 0, de lo contrario 0.
        """
        return np.where(n >= 0, 1.0, 0.0)

    def entrenar(self, P, T, N_epocas=100):
        """
        P: Matriz de ejemplos de entrenamiento (n_features, Q)
        T: Matriz de objetivos/deseados (n_clases, Q)
        N_epocas: Número de épocas de entrenamiento
        """
        # Q es el número total de ejemplos (columnas de P)
        Q = P.shape[1] 
        
        for epoca in range(N_epocas):
            errores_epoca = 0
            # Desde q = 1 a Q repetir (recorremos cada columna/muestra)
            for q in range(Q):
                # Extraemos p_q y t_q como vectores columna
                p_q = P[:, q].reshape(-1, 1) # Dimensiones: (n_features, 1)
                t_q = T[:, q].reshape(-1, 1) # Dimensiones: (n_clases, 1)
                
                # a_q = hardlim(W p_q + b)
                n = np.dot(self.W, p_q) + self.b
                a_q = self.hardlim(n)
                
                # e_q = t_q - a_q
                e_q = t_q - a_q
                
                # Si hay error, actualizamos los pesos y el bias
                if np.any(e_q != 0):
                    errores_epoca += 1
                    # W = W + e_q * p_q^T
                    self.W = self.W + np.dot(e_q, p_q.T)
                    # b = b + e_q
                    self.b = self.b + e_q
                    
            # (Opcional) Criterio de parada temprano: si no hay errores, dejamos de entrenar
            if errores_epoca == 0:
                print(f"Entrenamiento convergido en la época {epoca + 1}.")
                break
                
    def predecir(self, P):
        """
        Realiza la predicción para un conjunto de datos de entrada.
        """
        n = np.dot(self.W, P) + self.b
        return self.hardlim(n)

# ==========================================
# EJEMPLO DE USO: Compuerta Lógica OR
# ==========================================

if __name__ == "__main__":
    # Datos de entrada (P): 2 características, 4 ejemplos (Q=4)
    # [[0, 0, 1, 1],
    #  [0, 1, 0, 1]]
    P = np.array([[0, 0, 1, 1],
                  [0, 1, 0, 1]])
                  
    # Salidas deseadas (T) para la compuerta OR
    # [[0, 1, 1, 1]]
    T = np.array([[0, 1, 1, 1]])

    # Instanciamos el perceptrón (2 entradas, 1 salida)
    red = Perceptron(n_features=2, n_clases=1)
    
    # Entrenamos
    red.entrenar(P, T, N_epocas=20)
    
    # Probamos
    predicciones = red.predecir(P)
    
    print("\nResultados finales:")
    print(f"Pesos (W):\n{red.W}")
    print(f"Bias (b):\n{red.b}")
    print(f"Predicciones de la red: {predicciones.flatten()}")
    print(f"Objetivos reales (T):   {T.flatten()}")