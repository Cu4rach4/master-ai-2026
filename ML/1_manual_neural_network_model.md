# Guía de estudio: una neurona construida manualmente con NumPy

Documento asociado a `1_manual_neural_network_model.ipynb`.

## 1. Qué aprenderás

El notebook implementa un clasificador binario de imágenes sin utilizar una capa neuronal ya construida. Permite estudiar directamente:

- cómo se representa una imagen como vector;
- qué hacen los pesos y el sesgo;
- propagación hacia delante;
- entropía cruzada;
- cálculo de gradientes;
- descenso de gradiente;
- predicción y métricas binarias.

Aunque el título habla de red neuronal, el modelo central es **una sola neurona sigmoide**, matemáticamente equivalente a una regresión logística.

## 2. Problema binario con MNIST

MNIST contiene imágenes de dígitos de 28 × 28 píxeles. El notebook realiza dos experimentos:

1. distinguir `0` de `1`, un problema relativamente sencillo;
2. distinguir `5` de `6`, cuyas formas son más parecidas.

El filtrado conserva dos clases y las convierte a etiquetas binarias:

```python
class0 = 0
class1 = 1

x_train = x_train[np.isin(y_train, [class0, class1]), :, :]
y_train = 1 * (y_train[np.isin(y_train, [class0, class1])] > class0)
```

La expresión booleana produce `False` o `True`; multiplicarla por uno la transforma en `0` o `1`.

## 3. Dependencias y ejecución

El notebook instala `keras`, `tensorflow`, `scikit-image` y `matplotlib`, y trabaja principalmente con `numpy`, `keras.datasets.mnist` y gráficos.

Las funciones deben ejecutarse antes de las celdas de entrenamiento. La descarga inicial de MNIST requiere conexión. Para estudiar con reproducibilidad, fija una semilla antes de elegir ejemplos aleatorios:

```python
np.random.seed(42)
```

## 4. De imagen a vector

Cada imagen tiene forma `(28, 28)`. Una neurona espera un vector de características, por lo que se aplana a 784 valores:

```python
x_train_flat = x_train.reshape(x_train.shape[0], -1)
x_test_flat = x_test.reshape(x_test.shape[0], -1)
```

Las dimensiones conceptuales son:

- `X`: `(m, 784)`, con `m` ejemplos;
- `w`: `(784, 1)`, un peso por píxel;
- `b`: escalar;
- `Y`: `m` etiquetas binarias.

Cada peso representa cuánto influye un píxel en la predicción. El sesgo desplaza la frontera de decisión.

## 5. Sigmoide y propagación hacia delante

La neurona calcula dos operaciones:

\[
z = Xw + b
\]

\[
\hat{y} = \sigma(z) = \frac{1}{1 + e^{-z}}
\]

En el notebook:

```python
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

Y_hat = sigmoid(np.dot(w.T, X.T) + b)
```

`Y_hat` contiene valores entre cero y uno que se interpretan como probabilidades de la clase `1`.

## 6. Función de coste

La entropía cruzada binaria penaliza predicciones seguras pero equivocadas:

\[
J = -\frac{1}{m}\sum_i[y_i\log(\hat{y}_i)+(1-y_i)\log(1-\hat{y}_i)]
\]

El notebook la calcula dentro de `propagate`:

```python
cost = np.sum(
    np.dot(np.log(Y_hat), Y.T)
    + np.dot(np.log(1 - Y_hat), (1 - Y.T))
)
cost = -(1 / m) * cost
```

En implementaciones robustas se añade un `epsilon` pequeño antes del logaritmo para evitar `log(0)`.

## 7. Gradientes y descenso de gradiente

Los gradientes indican cómo cambia el coste al modificar cada parámetro:

```python
dw = np.dot(X.T, (Y_hat - Y).T) / m
db = np.sum(Y_hat - Y) / m
```

El descenso de gradiente actualiza en dirección opuesta al gradiente:

```python
w = w - learning_rate * dw
b = b - learning_rate * db
```

Si `learning_rate` es demasiado alto, el coste puede oscilar o divergir. Si es demasiado bajo, el aprendizaje será muy lento. La lista `costs` permite observar si el entrenamiento progresa.

## 8. Predicción

La función `predict` convierte probabilidades en clases usando `0.5`:

```python
A = sigmoid(np.dot(w.T, X.T) + b)

for i in range(A.shape[1]):
    if A[0, i] >= 0.5:
        Y_prediction[0, i] = 1
    else:
        Y_prediction[0, i] = 0
```

La misma operación puede vectorizarse:

```python
Y_prediction = (A >= 0.5).astype(int)
```

La versión vectorizada evita el bucle Python y expresa directamente la regla de decisión.

## 9. Métricas binarias

La matriz de confusión estándar usa:

- TP: real `1`, predicho `1`;
- TN: real `0`, predicho `0`;
- FP: real `0`, predicho `1`;
- FN: real `1`, predicho `0`.

En el notebook, `TP_calculator` cuenta coincidencias `0/0` y `TN_calculator` cuenta `1/1`. Esos nombres están invertidos respecto a la convención habitual si la clase positiva es `1`. Los cálculos pueden contar aciertos, pero interpretar precision o recall con nombres intercambiados conduce a errores.

Una alternativa menos ambigua es:

```python
tp = np.sum((y == 1) & (y_hat == 1))
tn = np.sum((y == 0) & (y_hat == 0))
fp = np.sum((y == 0) & (y_hat == 1))
fn = np.sum((y == 1) & (y_hat == 0))
```

## 10. Comparación: 0 vs 1 y 5 vs 6

Una sola neurona aprende una frontera lineal en el espacio de 784 píxeles. `0` y `1` suelen diferenciarse con facilidad porque sus trazos ocupan regiones distintas. `5` y `6` comparten más estructura visual, por lo que pueden requerir relaciones no lineales.

Esta comparación muestra un límite del modelo, no solo una dificultad del dataset. Añadir capas ocultas permite combinar píxeles en patrones más complejos.

## 11. Código explicado: ciclo completo

```python
w, b = initialize_weights(x_train_flat.shape[1])
parameters, grads, costs = gradient_descent(
    w,
    b,
    x_train_flat,
    y_train,
    num_iterations=2000,
    learning_rate=0.1,
)
y_prediction_test = predict(parameters['w'], parameters['b'], x_test_flat)
```

El orden lógico es inicializar, repetir forward/backward/update y finalmente predecir. Las aserciones de formas incluidas en las funciones ayudan a detectar incompatibilidades matriciales.

## 12. Puntos de atención

- Normalizar píxeles dividiendo por `255.0` suele facilitar la optimización.
- Añade `epsilon` en los logaritmos para estabilidad numérica.
- Comprueba coherencia entre las formas documentadas y las formas reales.
- Revisa la convención TP/TN antes de interpretar métricas.
- Una neurona sigmoide no constituye una red multicapa.
- La función `plot_random_examples` aparece redefinida; la segunda definición sustituye a la primera.

## 13. Ejercicios de estudio

1. Vectoriza `predict` eliminando el bucle.
2. Corrige los nombres de TP, TN, FP y FN y valida con un ejemplo pequeño.
3. Normaliza las imágenes y compara la curva de coste.
4. Prueba tasas `0.001`, `0.01` y `0.1`.
5. Añade epsilon a la entropía cruzada.
6. Visualiza `w` con forma `(28, 28)` e interpreta qué píxeles favorecen cada clase.
7. Explica por qué una capa oculta con activación no lineal puede mejorar `5 vs 6`.

## 14. Resumen

La neurona transforma 784 píxeles en una probabilidad, mide el error y ajusta pesos mediante gradientes. Implementar estas operaciones manualmente permite entender qué automatizan las librerías: cálculo matricial, diferenciación, optimización y evaluación.
