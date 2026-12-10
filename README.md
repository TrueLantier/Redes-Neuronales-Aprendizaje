# Redes Neuronales - Aprendizaje

Repositorio dedicado al estudio y la experimentación con **redes neuronales artificiales** mediante implementaciones en Python. El objetivo es comprender cómo funcionan distintos modelos, cómo se entrenan y qué papel desempeñan sus componentes matemáticos y computacionales.

Aquí se reúnen explicaciones, apuntes, ejercicios e implementaciones desarrolladas durante el aprendizaje de modelos como el **Perceptrón**, **Adaline** y las **redes neuronales multicapa**.

> **Estado del contenido:** el repositorio incluye actualmente implementaciones y ejercicios de Perceptrón y una red multicapa. La carpeta de Adaline está preparada, pero su implementación todavía está pendiente de incorporar.

## Contenido

El material está organizado dentro de `Curso-Uno`:

```text
Curso-Uno/
├── adaline/
├── perceptrón/
│   ├── Explicación.md
│   ├── Perceptrón.md
│   ├── PerceptrónDos.md
│   ├── Perceptron.py
│   ├── PerceptronDos.py
│   ├── ReconocimientoNumeros.py
│   ├── ejercicio_7segmentos.py
│   ├── perceptron_numpy.py
│   └── perceptron_puro.py
└── redesmulticapa/
    ├── notas.md
    └── xor_red_multicapa.py
```

### 1. Perceptrón

Se incluyen distintas versiones del algoritmo del perceptrón, desde una implementación con Python puro hasta otras que utilizan NumPy para trabajar con vectores y matrices.

Entre los ejemplos y ejercicios disponibles se encuentran:

- Entrenamiento de un perceptrón para resolver la compuerta lógica OR.
- Comparación entre una implementación sin librerías externas y otra basada en NumPy.
- Clasificación de dígitos representados mediante un display de siete segmentos.
- Ejercicios de clasificación de números según distintas categorías: pares, mayores que cinco y primos.
- Notas explicativas sobre el funcionamiento y el entrenamiento del modelo.

### 2. Adaline

El repositorio contempla también el estudio de la red **Adaline** (*Adaptive Linear Neuron*). Su directorio está creado, pero el código de esta implementación aún no se ha añadido.

### 3. Redes neuronales multicapa

Se incluye una red neuronal multicapa con arquitectura **2-2-1**, utilizada para aprender la función lógica XOR.

La implementación permite estudiar de forma explícita las principales etapas del entrenamiento:

- Propagación hacia delante (*forward propagation*).
- Función de activación tangente hiperbólica (`tanh`).
- Cálculo de la función de coste.
- Retropropagación del error (*backpropagation*).
- Actualización de pesos y sesgos mediante descenso del gradiente.

También se incluyen apuntes que desarrollan la arquitectura, las operaciones matemáticas y el proceso de aprendizaje.

## Tecnologías

- **Python 3**
- **NumPy**, para las implementaciones que requieren operaciones con arrays y matrices.

Algunos ejercicios del perceptrón están implementados con Python puro y no necesitan NumPy.

## Requisitos e instalación

Se recomienda utilizar un entorno virtual para mantener aisladas las dependencias del proyecto.

1. Clona el repositorio:

   ```bash
   git clone https://github.com/TrueLantier/Redes-Neuronales-Aprendizaje.git
   cd Redes-Neuronales-Aprendizaje
   ```

2. Crea y activa un entorno virtual (opcional, pero recomendado):

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

   En Windows, la activación se realiza con:

   ```powershell
   .venv\Scripts\activate
   ```

3. Instala NumPy:

   ```bash
   python -m pip install numpy
   ```

## Ejecutar algunos ejemplos

Desde la raíz del repositorio, puedes ejecutar los siguientes programas:

**Perceptrón para la compuerta OR:**

```bash
python "Curso-Uno/perceptrón/Perceptron.py"
```

**Ejercicio de reconocimiento de números:**

```bash
python "Curso-Uno/perceptrón/ReconocimientoNumeros.py"
```

**Red multicapa para XOR:**

```bash
python "Curso-Uno/redesmulticapa/xor_red_multicapa.py"
```

Los programas pueden ejecutarse de manera independiente. Consulta los archivos Markdown de cada directorio para conocer el desarrollo teórico y los detalles de las implementaciones.

## Propósito

Este repositorio tiene un enfoque principalmente **educativo**. Busca estudiar los fundamentos de las redes neuronales implementando sus algoritmos y operaciones de manera explícita, en lugar de depender desde el principio de frameworks de alto nivel.

El contenido puede ampliarse progresivamente con nuevos modelos, ejercicios, experimentos y explicaciones.
