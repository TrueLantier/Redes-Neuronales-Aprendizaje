import numpy as np
from PerceptronDos import Perceptron


# Cada fila representa los segmentos a, b, c, d, e, f, g.
# El orden de las filas corresponde a los numeros del 0 al 9.
X = np.array([
    [1, 1, 1, 1, 1, 1, 0],  # 0
    [0, 1, 1, 0, 0, 0, 0],  # 1
    [1, 1, 0, 1, 1, 0, 1],  # 2
    [1, 1, 1, 1, 0, 0, 1],  # 3
    [0, 1, 1, 0, 0, 1, 1],  # 4
    [1, 0, 1, 1, 0, 1, 1],  # 5
    [1, 0, 1, 1, 1, 1, 1],  # 6
    [1, 1, 1, 0, 0, 0, 0],  # 7
    [1, 1, 1, 1, 1, 1, 1],  # 8
    [1, 1, 1, 1, 0, 1, 1]   # 9
], dtype=int)


# Cada matriz contiene la respuesta esperada para los numeros del 0 al 9.
# 1 significa que el numero pertenece a la categoria; 0 significa que no.
resultados = {
    "1": ("Numeros pares", np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0])),
    "2": ("Numeros mayores que 5", np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1])),
    "3": ("Numeros primos", np.array([0, 0, 1, 1, 0, 1, 0, 1, 0, 0]))
}


def main():
    print("RECONOCIMIENTO DE NUMEROS CON UN PERCEPTRON")
    print("1. Numeros pares")
    print("2. Numeros mayores que 5")
    print("3. Numeros primos")

    opcion = input("Selecciona la matriz de resultados que deseas utilizar: ")

    if opcion not in resultados:
        print("Opcion no valida.")
        return

    nombre_categoria, y = resultados[opcion]

    print(f"\nCategoria seleccionada: {nombre_categoria}")
    print("Matriz de resultados:")
    print(y)

    # Se crea un perceptron con 7 entradas y una salida.
    # Se permiten hasta 500 epocas para dar tiempo a la convergencia.
    perceptron = Perceptron(n_inputs=7, max_epochs=500, seed=42)

    # Entrenamos usando los 10 patrones y SOLO la matriz seleccionada.
    perceptron.fit(X, y)

    print("\nRESULTADO DEL ENTRENAMIENTO")
    print(f"Epocas utilizadas: {perceptron.epochs_used}")
    print(f"Convergio: {'Si' if perceptron.converged else 'No'}")

    # Probamos el perceptron con los mismos 10 patrones.
    predicciones = perceptron.predict(X)

    print("\nCOMPROBACION")
    print("Numero | Esperado | Predicho | Resultado")
    print("-----------------------------------------")

    for numero, esperado, predicho in zip(range(10), y, predicciones):
        estado = "Correcto" if esperado == predicho else "Error"
        print(f"{numero:6} | {esperado:8} | {predicho:8} | {estado}")


if __name__ == "__main__":
    main()
