# Guía de estudio: de una neurona a una MLP con PyTorch

Documento asociado a `1_red_neuronal_desde_cero.ipynb`.

## 1. Qué aprenderás

Este notebook mantiene visible el ciclo de aprendizaje, pero utiliza tensores y diferenciación automática de PyTorch. Aprenderás a:

- elegir CPU, CUDA o MPS;
- preparar MNIST como tensores;
- entrenar manualmente una neurona sigmoide;
- comprender `requires_grad` y `backward()`;
- evaluar con accuracy y matriz de confusión;
- construir una red multicapa con `nn.Module`.

## 2. Compatibilidad y dependencias

Se utilizan `torch`, `torchvision`, `numpy`, `matplotlib` y `scikit-learn`. El notebook selecciona el mejor dispositivo disponible:

```python
def elegir_dispositivo():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')
```

- **CUDA:** GPU NVIDIA.
- **MPS:** aceleración de Apple Silicon.
- **CPU:** opción universal, normalmente más lenta.

Datos y parámetros deben encontrarse en el mismo dispositivo. Mezclar un tensor CPU con pesos CUDA produce un error.

## 3. Tensores y datos MNIST

`torchvision.datasets.MNIST` descarga imágenes y etiquetas. Después se filtran dos clases:

```python
def filtrar_dos_clases(X, y, clase0, clase1):
    mascara = (y == clase0) | (y == clase1)
    X_sel = X[mascara]
    y_sel = (y[mascara] == clase1).long()
    return X_sel, y_sel
```

La primera clase se convierte en `0` y la segunda en `1`. Para la pérdida binaria, las etiquetas se transforman después a `float`.

## 4. De imagen a entrada neuronal

```python
X_train_flat = X_train.reshape(len(X_train), -1).to(device)
y_train_dev = y_train.float().to(device)
```

La forma cambia de `(N, 28, 28)` a `(N, 784)`. Cada fila es una imagen y cada columna un píxel. El tensor se mueve al dispositivo antes de entrenar.

## 5. Una neurona artificial

La neurona calcula:

\[
\hat{y}=\sigma(Xw+b)
\]

Los parámetros se crean con seguimiento de gradientes:

```python
w = torch.zeros((n, 1), device=device, requires_grad=True)
b = torch.zeros(1, device=device, requires_grad=True)
```

`requires_grad=True` indica a PyTorch que registre operaciones para obtener derivadas posteriormente.

## 6. Las cuatro fases del aprendizaje

### 6.1 Forward

```python
z = X @ w + b
y_hat = torch.sigmoid(z).squeeze()
```

Se calculan logits y probabilidades.

### 6.2 Loss

```python
eps = 1e-7
loss = -torch.mean(
    y * torch.log(y_hat + eps)
    + (1 - y) * torch.log(1 - y_hat + eps)
)
```

`eps` evita logaritmos de cero.

### 6.3 Backward

```python
loss.backward()
```

Autograd recorre el grafo en sentido inverso y deposita los gradientes en `w.grad` y `b.grad`.

### 6.4 Update

```python
with torch.no_grad():
    w -= lr * w.grad
    b -= lr * b.grad
    w.grad.zero_()
    b.grad.zero_()
```

La actualización no debe formar parte del nuevo grafo, por eso se usa `torch.no_grad()`. Los gradientes se acumulan por defecto; hay que reiniciarlos en cada iteración.

## 7. Evaluación y matriz de confusión

Durante evaluación no se necesitan gradientes:

```python
def predecir(X, w, b):
    with torch.no_grad():
        return (torch.sigmoid(X @ w + b).squeeze() > 0.5).long()
```

Accuracy mide aciertos globales. La matriz de confusión separa los tipos de acierto y error. Antes de pasar tensores a scikit-learn se copian a CPU y se convierten a NumPy.

## 8. El caso 5 vs 6

El segundo experimento reutiliza el pipeline con dígitos visualmente más parecidos. Si la neurona única pierde rendimiento, la causa probable es su frontera lineal: solo puede separar el espacio mediante un hiperplano.

Este caso motiva la capa oculta. No basta con entrenar más iteraciones si la familia de funciones del modelo no puede representar la separación necesaria.

## 9. De una neurona a una MLP

```python
class MLP(nn.Module):
    def __init__(self, n_entrada, n_oculta=128):
        super().__init__()
        self.red = nn.Sequential(
            nn.Linear(n_entrada, n_oculta),
            nn.ReLU(),
            nn.Linear(n_oculta, 1),
        )

    def forward(self, x):
        return self.red(x).squeeze(1)
```

La primera capa aprende 128 combinaciones de los píxeles. ReLU introduce no linealidad; sin ella, dos capas lineales consecutivas equivaldrían a una sola transformación lineal. La salida entrega un **logit**, no una probabilidad.

## 10. Entrenamiento de la MLP

```python
modelo = MLP(X.shape[1]).to(device)
optimizador = torch.optim.Adam(modelo.parameters(), lr=lr)
criterio = nn.BCEWithLogitsLoss()

logits = modelo(X)
loss = criterio(logits, y)
optimizador.zero_grad()
loss.backward()
optimizador.step()
```

`BCEWithLogitsLoss` combina sigmoide y entropía cruzada de forma numéricamente estable. Por eso no debe aplicarse otra sigmoide antes de calcular la pérdida. Para predecir sí se transforma el logit con sigmoide o se compara directamente con cero.

Adam realiza actualizaciones adaptativas; sustituye el update manual, pero conserva el mismo ciclo conceptual.

## 11. Código explicado: autograd

Autograd funciona porque cada operación crea referencias a sus entradas. Al llamar `backward()`, PyTorch aplica la regla de la cadena desde la pérdida hasta los parámetros.

```python
loss.backward()       # calcula derivadas
print(w.grad.shape)   # misma forma que w
```

`detach()` devuelve un tensor separado del grafo. El notebook lo usa al devolver los parámetros entrenados para evitar conservar innecesariamente el historial.

## 12. Puntos de atención

- Todos los tensores de una operación deben estar en el mismo dispositivo.
- Reinicia gradientes antes de cada actualización.
- No combines una sigmoide previa con `BCEWithLogitsLoss`.
- Usa `model.eval()` y `torch.no_grad()` durante evaluación.
- Fija semillas, pero recuerda que ciertos kernels de GPU aún pueden variar.
- Entrenar con todo MNIST en un único lote es didáctico; en proyectos grandes se usan `DataLoader` y mini-batches.
- La MLP aprende relaciones no lineales, pero no explota la estructura espacial tan bien como una red convolucional.

## 13. Ejercicios de estudio

1. Imprime las formas de `X`, `w`, `b`, `z` y `y_hat` en una iteración.
2. Omite temporalmente `zero_()` y observa qué ocurre con los gradientes.
3. Sustituye la pérdida manual por `BCEWithLogitsLoss` usando logits.
4. Prueba capas ocultas de 16, 64 y 256 neuronas.
5. Elimina ReLU y explica por qué disminuye la capacidad no lineal.
6. Entrena con mini-batches mediante `DataLoader`.
7. Compara accuracy, precision, recall y matriz de confusión para `5 vs 6`.
8. Diseña una CNN pequeña y explica qué información espacial conserva.

## 14. Resumen

PyTorch automatiza las derivadas y la actualización, pero el aprendizaje conserva cuatro fases: forward, loss, backward y update. La neurona única muestra el mecanismo básico; la MLP añade representaciones ocultas y no linealidad para resolver fronteras más complejas.
