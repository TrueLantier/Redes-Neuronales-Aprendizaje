Vamos a construir esta red desde cero, incluyendo las matemáticas que hay detrás del entrenamiento. No quiero que te quedes únicamente con un código que resuelve XOR: lo importante es que entiendas cómo la red aprende a resolver un problema que una neurona individual no puede solucionar.

Utilizaremos **Python + NumPy**, sin TensorFlow, PyTorch ni Scikit-learn. Así podrás ver exactamente qué operaciones realiza la red y cómo funciona la retropropagación.

# **1. Entendiendo el problema: XOR**

Primero, tenemos la siguiente tabla de verdad:

| \\(p_1\\) | \\(p_2\\) | XOR |
| --------- | --------- | --- |
| 0         | 0         | -1  |
| 0         | 1         | 1   |
| 1         | 0         | 1   |
| 1         | 1         | -1  |

Observa algo importante: estamos utilizando `-1` y `1` como resultados, no `0` y `1`.

Esto tiene relación con la función de activación que utilizaremos más adelante: la tangente hiperbólica, que devuelve valores entre -1 y 1.

Nuestro conjunto de entrenamiento tendrá cuatro ejemplos:

\\[ X = \begin{bmatrix} 0 & 0\\\ 0 & 1\\\ 1 & 0\\\ 1 & 1 \end{bmatrix} \\]

\\[ Y = \begin{bmatrix} -1\\\ 1\\\ 1\\\ -1 \end{bmatrix} \\]

¿Por qué este problema es interesante?

Mira la distribución de los puntos:

[Neural Nets - units and decision boundaries](https://images.openai.com/static-rsc-4/Z_uW1vm6pIiCHshkhpQMhmxC1ykYFpwhbKP3TpiBO7xCI9BvaUvzst5Gm5_gU00wSv9jwOCtxpelRgSUYCVWzzxwdyeO1xO4cCkZq6DZS_AQy5ina9LSovCD9rgjWWRBMZDdgEfotGSxpKKuzNgqX5802_xUXqPhg5cSKArFLac?purpose=inline)

[jarvmiller.github.io](https://jarvmiller.github.io/2017/10/14/neural-nets-pt1/?utm_source=chatgpt.com)

Los puntos de una misma clase están en esquinas opuestas.

No existe una recta que permita separar correctamente los puntos positivos de los negativos.

Esto es precisamente lo que significa que XOR no es linealmente separable.

Una neurona individual, con una combinación lineal de sus entradas y una función de activación, no puede resolver este problema. Necesitamos introducir una capa oculta.

# **2. La arquitectura: ¿por qué S² = 1 y qué valor elegimos para S¹?**

Esta es una de las partes más importantes del ejercicio.

En el esquema aparecen:

- \\(R=2\\)
- \\(S^1=?\\)
- \\(S^2=1\\)

Vamos a interpretar cada uno.

**R = 2**

Tenemos dos entradas: \\(p_1\\) y \\(p_2\\).

**S² = 1**

La segunda capa tiene una única neurona.

¿Por qué?

Porque queremos obtener un resultado por cada combinación de entradas. XOR es una función que recibe dos valores y devuelve uno.

Nuestra salida será un único número:

\\[ a^2 \in (-1,1) \\]

Por ejemplo, para la entrada `(0,1)`, queremos que la red produzca un valor próximo a `1`.

No necesitamos dos neuronas de salida, ni cuatro. Solamente una.

**S¹ = ?**

Aquí está la decisión de diseño.

Voy a elegir:

\\[ \boxed{S^1=2} \\]

Es decir, utilizaremos dos neuronas en la capa oculta.

Nuestra arquitectura será:

## **Red neuronal 2–2–1**

**Entradas**

# **2**

p₁, p₂

**Oculta**

# **2**

S¹ = 2

**Salida**

# **1**

S² = 1

Dos capas de neuronas con parámetros entrenables. La capa de entrada no cuenta como capa neuronal entrenable.

¿Por qué dos neuronas ocultas?

Una forma muy interesante de entenderlo es descomponer XOR en otras operaciones lógicas:

\\[ XOR(p_1,p_2)=OR(p_1,p_2)\ AND\ NAND(p_1,p_2) \\]

Podemos hacer que las dos neuronas ocultas aprendan estas funciones:

| Entrada | OR | NAND | AND de ambas |
| ------- | -- | ---- | ------------ |
| 0, 0    | 0  | 1    | 0            |
| 0, 1    | 1  | 1    | 1            |
| 1, 0    | 1  | 1    | 1            |
| 1, 1    | 1  | 0    | 0            |

¡Ahí tenemos XOR!

Las dos neuronas ocultas construyen dos características intermedias. La neurona de salida combina esas características para obtener el resultado.

Esta es una manera de entender por qué dos neuronas ocultas son suficientes.

No obstante, hay un matiz: la diapositiva no establece que \\(S^1=2\\); lo deja como incógnita. Nosotros hemos elegido dos porque es una arquitectura pequeña y habitual que puede resolver XOR. También podríamos utilizar más neuronas, aunque para este problema no las necesitamos.

# **3. Función de activación: tangente hiperbólica**

La diapositiva utiliza la denominada sigmoide tangencial.

Su expresión es:

\\[ f(n)=\frac{e^n-e^{-n}}{e^n+e^{-n}} \\]

Esto es exactamente la función:

\\[ \boxed{f(n)=\tanh(n)} \\]

En Python:

```
np.tanh(n)
```

¿Por qué utilizamos esta función?

Porque necesitamos introducir no linealidad en la red. Sin funciones de activación no lineales, encadenar varias capas de operaciones lineales seguiría produciendo una transformación lineal, y no solucionaríamos el problema XOR.

Además, tiene una propiedad muy útil:

\\[ -1 < \tanh(n) < 1 \\]

Coincide con el intervalo de nuestros valores objetivo.

Pero hay otra propiedad especialmente importante para la retropropagación.

La derivada de la tangente hiperbólica es:

\\[ \boxed{f'(n)=1-\tanh^2(n)} \\]

Como nuestra activación es \\(a=\tanh(n)\\), podemos escribirla así:

\\[ \boxed{f'(n)=1-a^2} \\]

¡Es exactamente la expresión que aparece en tu diapositiva!

La matriz diagonal que aparece allí representa las derivadas de las neuronas de una capa. En el código podremos calcularlas directamente mediante multiplicaciones elemento a elemento, sin construir matrices diagonales.

# **4. Propagación hacia delante (Forward Propagation)**

Ahora vamos a implementar la primera parte de la red.

El esquema de tu diapositiva representa dos operaciones por capa:

1. Multiplicación de las entradas por los pesos y suma del sesgo.
2. Aplicación de la función de activación.

Para la primera capa:

\\[ n^1=W^1p+b^1 \\]

\\[ a^1=f(n^1) \\]

Para la segunda:

\\[ n^2=W^2a^1+b^2 \\]

\\[ a^2=f(n^2) \\]

Vamos por partes.

## **4.1 Los pesos y los sesgos**

Tenemos dos capas entrenables.

Los pesos de la primera capa serán:

\\[ W^1= \begin{bmatrix} w\_{11} & w\_{12}\\\ w\_{21} & w\_{22} \end{bmatrix} \\]

¿Por qué cuatro pesos?

Porque hay dos neuronas ocultas, y cada una recibe las dos entradas.

Cada neurona tiene también su propio sesgo:

\\[ b^1= \begin{bmatrix} b_1 & b_2 \end{bmatrix} \\]

En la segunda capa:

\\[ W^2= \begin{bmatrix} w\_{31} & w\_{32} \end{bmatrix} \\]

\\[ b^2= \begin{bmatrix} b_3 \end{bmatrix} \\]

La salida tiene dos conexiones procedentes de las dos neuronas ocultas.

En total tenemos:

- 4 pesos en la primera capa.
- 2 pesos en la segunda capa.
- 2 sesgos en la primera capa.
- 1 sesgo en la segunda capa.

**9 parámetros entrenables.**

Los pesos determinan la influencia que tiene cada conexión. Los sesgos permiten desplazar los umbrales de activación de las neuronas.

## **4.2 Representando los datos con NumPy**

Como vamos a procesar los cuatro ejemplos simultáneamente, utilizaremos matrices.

```
import numpy as npX = np.array([    [0, 0],    [0, 1],    [1, 0],    [1, 1]], dtype=float)Y = np.array([    [-1],    [1],    [1],    [-1]], dtype=float)
```

Un detalle importante: cada fila representa un ejemplo.

Por tanto:

\\[ X\in\mathbb{R}^{4\times2} \\]

\\[ Y\in\mathbb{R}^{4\times1} \\]

Tenemos cuatro ejemplos, dos entradas y una salida para cada ejemplo.

## **4.3 Inicialización de los parámetros**

Los pesos no pueden comenzar todos en cero.

Si inicializáramos las dos neuronas ocultas exactamente igual, recibirían los mismos gradientes y podrían terminar aprendiendo lo mismo. No desarrollarían características distintas.

Por eso utilizaremos valores aleatorios.

Además, utilizaremos una inicialización llamada Glorot o Xavier, que establece un intervalo de inicialización relacionado con el número de conexiones de las capas.

Para una capa:

\\[ L=\sqrt{\frac{6}{fan\_{in}+fan\_{out}}} \\]

Donde:

- `fan_in`: número de conexiones que recibe cada neurona.
- `fan_out`: número de conexiones que salen hacia la capa siguiente.

En Python:

```
rng = np.random.default_rng(42)limit1 = np.sqrt(6 / (2 + 2))W1 = rng.uniform(-limit1, limit1, (2, 2))b1 = np.zeros((1, 2))limit2 = np.sqrt(6 / (2 + 1))W2 = rng.uniform(-limit2, limit2, (1, 2))b2 = np.zeros((1, 1))
```

Utilizamos una semilla (`42`) para que los resultados sean reproducibles.

Los sesgos comienzan en cero.

## **4.4 Calculando la primera capa**

Ahora realizamos:

\\[ Z^1=X(W^1)^T+b^1 \\]

¿Por qué aparece la transpuesta de \\(W^1\\)?

Por cómo hemos organizado los datos: cada ejemplo está en una fila.

Las dimensiones son:

\\[ (4\times2)(2\times2)+(1\times2) \\]

El resultado es:

\\[ Z^1\in\mathbb{R}^{4\times2} \\]

Tenemos dos valores de entrada para cada una de las cuatro observaciones, así que obtenemos dos valores de entrada neta para cada ejemplo y cada neurona oculta.

En Python:

```
Z1 = X @ W1.T + b1A1 = np.tanh(Z1)
```

`Z1` contiene las sumas ponderadas antes de la activación.

`A1` contiene las activaciones de las dos neuronas ocultas.

El símbolo `@` realiza la multiplicación matricial de NumPy.

## **4.5 Calculando la salida**

Ahora utilizamos las activaciones anteriores:

\\[ Z^2=A^1(W^2)^T+b^2 \\]

Dimensiones:

\\[ (4\times2)(2\times1)+(1\times1) \\]

Obtenemos:

\\[ Z^2\in\mathbb{R}^{4\times1} \\]

Aplicamos nuevamente la tangente hiperbólica:

```
Z2 = A1 @ W2.T + b2A2 = np.tanh(Z2)
```

`A2` contiene las predicciones de nuestra red.

Por ejemplo, para las cuatro entradas obtendremos cuatro predicciones. Inicialmente no tendrán por qué parecerse a XOR. Precisamente para eso entrenaremos la red.

# **5. ¿Cómo aprende la red? Función de coste**

Aquí comienza la parte interesante.

Nuestra red genera predicciones, pero ¿cómo sabe si lo está haciendo bien?

Tenemos que comparar lo que produce con los valores que debería producir.

Utilizaremos el error cuadrático medio, con un factor \\(1/2\\) que facilita la derivación:

\\[ \boxed{ L=\frac{1}{2m}\sum\_{i=1}^{m}(a_i^2-y_i)^2 } \\]

Donde:

- \\(m=4\\): número de ejemplos.
- \\(a_i^2\\): predicción de la red.
- \\(y_i\\): resultado esperado.

Por ejemplo, imaginemos que para una entrada la red produce:

\\[ a^2=0.7 \\]

Pero debería producir:

\\[ y=1 \\]

El error cuadrático sería:

\\[ (0.7-1)^2=0.09 \\]

Cuanto menor sea el coste, mejor está aprendiendo la red.

En Python:

```
loss = 0.5 * np.mean((A2 - Y) ** 2)
```

¿Por qué multiplicamos por `0.5`?

Para simplificar las derivadas. Al derivar un cuadrado aparece un factor 2 que se cancela con ese \\(1/2\\).

**Nuestro objetivo es encontrar los pesos y sesgos que minimicen esta función de coste.**

¿Cómo podemos conseguirlo?

Mediante descenso del gradiente y retropropagación.

# **6. Retropropagación (Backpropagation)**

Esta es probablemente la parte más importante del ejercicio.

La idea es sencilla de expresar:

1. La red calcula una predicción.
2. Comparamos esa predicción con el resultado esperado.
3. Calculamos cómo contribuye cada peso y cada sesgo al error.
4. Modificamos esos parámetros para reducir el error.
5. Repetimos el proceso.

La retropropagación utiliza la regla de la cadena para calcular las derivadas del coste respecto a los parámetros de la red.

Vamos a derivarlas.

## **6.1 Empezamos por la capa de salida**

Nuestro coste es:

\\[ L=\frac{1}{2m}\sum\_{i=1}^{m}(a_i^2-y_i)^2 \\]

Primero calculamos la derivada respecto a la activación de salida:

\\[ \frac{\partial L}{\partial A^2} = \frac{A^2-Y}{m} \\]

Pero nuestra activación depende de \\(Z^2\\), mediante la tangente hiperbólica.

Sabemos que:

\\[ \frac{\partial A^2}{\partial Z^2} = 1-(A^2)^2 \\]

Aplicamos la regla de la cadena:

\\[ \frac{\partial L}{\partial Z^2} = \frac{\partial L}{\partial A^2} \cdot \frac{\partial A^2}{\partial Z^2} \\]

Por tanto:

\\[ \boxed{ \delta^2= \frac{(A^2-Y)\odot(1-(A^2)^2)}{m} } \\]

Aquí utilizamos \\(\odot\\) para representar la multiplicación elemento a elemento.

En código:

```
dZ2 = (A2 - Y) * (1 - A2**2) / m
```

¿Qué representa `dZ2`?

Es la derivada del coste respecto a las sumas ponderadas de la capa de salida.

Nos dice cómo cambia el coste cuando modificamos esas sumas ponderadas.

## **6.2 Calculamos los gradientes de W² y b²**

Recordemos:

\\[ Z^2=A^1(W^2)^T+b^2 \\]

Queremos conocer cómo afecta cada peso de esta capa al coste.

Aplicando la regla de la cadena:

\\[ \boxed{ \frac{\partial L}{\partial W^2} = (\delta^2)^T A^1 } \\]

Para el sesgo:

\\[ \boxed{ \frac{\partial L}{\partial b^2} = \sum \delta^2 } \\]

En Python:

```
dW2 = dZ2.T @ A1db2 = np.sum(dZ2, axis=0, keepdims=True)
```

¿Por qué sumamos en `db2`?

Porque el mismo sesgo participa en el cálculo de los cuatro ejemplos. Tenemos que acumular su contribución al gradiente.

## **6.3 Retrocedemos hacia la capa oculta**

Ahora viene el paso característico de la retropropagación.

Tenemos que calcular cómo afecta el error de salida a las neuronas ocultas.

Recuerda que:

\\[ Z^2=A^1(W^2)^T+b^2 \\]

La salida depende de las activaciones ocultas a través de los pesos \\(W^2\\).

Por tanto:

\\[ \frac{\partial L}{\partial A^1} = \delta^2 W^2 \\]

En Python:

```
dA1 = dZ2 @ W2
```

Pero todavía no tenemos la derivada respecto a las sumas ponderadas de la capa oculta.

Necesitamos aplicar otra vez la derivada de la función de activación:

\\[ A^1=\tanh(Z^1) \\]

Sabemos que:

\\[ \frac{\partial A^1}{\partial Z^1}=1-(A^1)^2 \\]

Por tanto:

\\[ \boxed{ \delta^1= (\delta^2 W^2)\odot(1-(A^1)^2) } \\]

En código:

```
dZ1 = dA1 * (1 - A1**2)
```

Fíjate en lo que acabamos de hacer.

El error de salida ha viajado hacia atrás a través de los pesos de la segunda capa y ha llegado hasta las neuronas ocultas.

Esto es precisamente lo que permite entrenar las capas anteriores aunque no tengan una respuesta correcta individual proporcionada por los datos.

## **6.4 Calculamos los gradientes de W¹ y b¹**

Recordamos:

\\[ Z^1=X(W^1)^T+b^1 \\]

Aplicando de nuevo la regla de la cadena:

\\[ \boxed{ \frac{\partial L}{\partial W^1} = (\delta^1)^T X } \\]

Y para los sesgos:

\\[ \boxed{ \frac{\partial L}{\partial b^1} = \sum \delta^1 } \\]

En Python:

```
dW1 = dZ1.T @ Xdb1 = np.sum(dZ1, axis=0, keepdims=True)
```

Ya hemos calculado todos los gradientes de la red.

**Resumen de la retropropagación**

**Capa de salida**

\\[ \delta^2=\frac{(A^2-Y)\odot(1-(A^2)^2)}{m} \\]

\\[ dW^2=(\delta^2)^TA^1 \\]

\\[ db^2=\sum\delta^2 \\]

Propagamos el error hacia atrás mediante W²

**Capa oculta**

\\[ \delta^1=(\delta^2W^2)\odot(1-(A^1)^2) \\]

\\[ dW^1=(\delta^1)^TX \\]

\\[ db^1=\sum\delta^1 \\]

## **6.5 Actualizamos los pesos y los sesgos**

Ya tenemos las derivadas. Ahora utilizamos el descenso del gradiente.

La regla es:

\\[ \boxed{ W\_{\text{nuevo}}=W\_{\text{anterior}}- \alpha\frac{\partial L}{\partial W} } \\]

Lo mismo para los sesgos.

\\(\alpha\\) representa la tasa de aprendizaje (*learning rate*).

En nuestro caso utilizaremos:

\\[ \alpha=0.1 \\]

En Python:

```
W2 -= learning_rate * dW2b2 -= learning_rate * db2W1 -= learning_rate * dW1b1 -= learning_rate * db1
```

¿Por qué restamos?

Porque queremos desplazarnos en la dirección opuesta al gradiente, que es la dirección de mayor crecimiento local del coste.

Al restarlo, buscamos reducir el error.

Y después volvemos a ejecutar la propagación hacia delante para obtener nuevas predicciones.

Este proceso se repite muchas veces.

# **7. Implementación completa en Python**

Ahora que conocemos todas las operaciones, podemos reunirlas en un programa.

He separado la propagación hacia delante y el entrenamiento para que puedas identificar fácilmente las responsabilidades de cada parte.



Implementación comprobada

&#x20;Solo requiere NumPy



También he preparado el archivo para que puedas ejecutarlo directamente en PyCharm:

Descargar xor_red_multicapa.py⁠

Este es el código completo:

```
import numpy as np# --------------------------------------------------# 1. DATOS DE ENTRENAMIENTO# --------------------------------------------------X = np.array([    [0, 0],    [0, 1],    [1, 0],    [1, 1]], dtype=float)Y = np.array([    [-1],    [1],    [1],    [-1]], dtype=float)# --------------------------------------------------# 2. PROPAGACION HACIA DELANTE# --------------------------------------------------def forward(X, W1, b1, W2, b2):    # Primera capa: dos neuronas ocultas    Z1 = X @ W1.T + b1    A1 = np.tanh(Z1)    # Segunda capa: una neurona de salida    Z2 = A1 @ W2.T + b2    A2 = np.tanh(Z2)
```

# **8. Resultados del entrenamiento**

Al ejecutar el programa con la semilla indicada, obtenemos:

**Entrenamiento**

Convergencia

Épocas ejecutadas

# **23 667**

Error final

# **0.0001**

| Entrada  | Esperado | Predicción |
| -------- | -------- | ---------- |
| `[0, 0]` | -1       | -0.9849    |
| `[0, 1]` | 1        | 0.9878     |
| `[1, 0]` | 1        | 0.9879     |
| `[1, 1]` | -1       | -0.9833    |

&#x20;Las cuatro clasificaciones son correctas.

Observa que la salida no es exactamente -1 o 1.

Eso es normal. La tangente hiperbólica produce valores que se aproximan asintóticamente a esos extremos.

Para clasificar, utilizamos el cero como umbral:

\\[ a^2\geq0\Rightarrow XOR=1 \\]

\\[ a^2<0\Rightarrow XOR=-1 \\]

Y hemos conseguido nuestro objetivo.

# **9. Algunas cuestiones importantes que debes comprender**

Antes de dar por terminado el ejercicio, quiero destacar varios detalles.

**¿Por qué entrenamos 23 667 épocas?**

No es un número que hayamos calculado matemáticamente de antemano. El entrenamiento se detiene cuando el coste alcanza el umbral que establecimos:

\\[ L\leq 10^{-4} \\]

La cantidad de épocas depende de la inicialización, la tasa de aprendizaje, la arquitectura y la función de coste.

**¿Qué pasa si modificamos el learning rate?**

Si lo hacemos demasiado pequeño, el aprendizaje puede ser muy lento. Si es demasiado grande, podemos saltarnos repetidamente el mínimo o incluso provocar que el coste diverja.

**¿Por qué no utilizamos directamente XOR como una función dentro del programa?**

Porque el propósito es que la red aprenda la relación a partir de los ejemplos. Durante el entrenamiento, los resultados deseados se utilizan para calcular el error, pero la red no conoce la operación XOR.

**¿Qué significa realmente que la red haya aprendido?**

Que ha encontrado una combinación de nueve parámetros (pesos y sesgos) que consigue transformar las entradas en las salidas deseadas. No hemos programado explícitamente las reglas OR, NAND y AND: esa descomposición solamente nos ayudó a comprender por qué la arquitectura es capaz de resolver el problema.

# **10. Comprobación de conocimientos**

Te propongo unas preguntas para comprobar que has entendido el procedimiento, especialmente la retropropagación. No te pongo las respuestas todavía.

**Preguntas de autoevaluación**

0/6 pistas consultadas

**1. ¿Por qué una red con dos entradas, una capa oculta con dos neuronas y una salida puede resolver XOR, mientras que una única neurona no puede hacerlo?**

Mostrar pista

**2. Si tuviéramos tres entradas y siguiéramos queriendo una única salida, ¿qué dimensiones tendrían W¹ y W² si conservamos dos neuronas ocultas?**

Mostrar pista

**3. ¿Por qué calculamos primero dZ² y después dZ¹? ¿Qué papel desempeña W² al retropropagar el error?**

Mostrar pista

**4. ¿Qué sucedería si eliminásemos las funciones tanh y dejásemos únicamente multiplicaciones de matrices y sumas?**

Mostrar pista

**5. ¿Por qué los pesos se inicializan aleatoriamente y no todos a cero?**

Mostrar pista

**6. ¿Qué diferencia existe entre aumentar el número de épocas y aumentar la tasa de aprendizaje?**

Mostrar pista

Mi recomendación es que no avances todavía a TensorFlow o PyTorch sin comprender este ejercicio. Esta implementación te enseña las operaciones fundamentales que realizan esos frameworks por debajo: propagación, cálculo del coste, regla de la cadena, gradientes y actualización de parámetros.

Cuando puedas implementar y explicar esta red sin consultar las fórmulas, habrás adquirido una base matemática y algorítmica bastante importante para estudiar redes neuronales más complejas.