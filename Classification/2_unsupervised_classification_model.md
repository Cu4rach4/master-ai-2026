# Guía de estudio: clasificación no supervisada con UMAP y HDBSCAN

Documento asociado a `2_unsupervised_classification_model.ipynb`.

## 1. Qué aprenderás

Este notebook intenta descubrir grupos en el dataset Wine sin entregar las clases reales al algoritmo. Estudiarás:

- diferencia entre aprendizaje supervisado y no supervisado;
- importancia del escalado;
- reducción dimensional con UMAP;
- clustering basado en densidad con HDBSCAN;
- búsqueda de hiperparámetros con Optuna;
- evaluación posterior mediante etiquetas conocidas.

## 2. Problema y conjunto de datos Wine

El dataset contiene medidas químicas de vinos pertenecientes a tres cultivares. Las clases existen, pero se reservan para interpretar el resultado. Durante el clustering solo deben utilizarse las características.

```python
wine = fetch_ucirepo(id=109)
df_train_raw = wine.data.features
df_target_raw = wine.data.targets
```

Si las clases se utilizaran para formar los grupos, el proceso dejaría de ser no supervisado.

## 3. Dependencias y ejecución

Se requieren `pandas`, `numpy`, `matplotlib`, `scikit-learn`, `ucimlrepo`, `umap-learn`, `hdbscan` y `optuna`.

Ejecuta las celdas en orden y fija semillas cuando quieras comparar experimentos. UMAP puede variar entre ejecuciones si `random_state` no está activado.

## 4. Análisis exploratorio

Todas las variables describen propiedades numéricas, como alcohol, ácido málico, magnesio, fenoles y color. `describe()` permite comparar rangos, dispersión y valores extremos.

La función `plot_num_feat` discretiza una variable en intervalos y muestra cómo se distribuyen las clases conocidas. Esto sirve para estudiar el dataset, pero esas etiquetas no deben alimentar UMAP ni HDBSCAN.

Una variable con rango de cientos puede dominar una distancia euclídea frente a otra cuyo rango es menor que uno. De ahí la necesidad de escalar.

## 5. Escalado

`StandardScaler` transforma cada columna para que tenga aproximadamente media cero y desviación estándar uno:

```python
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

Esto no hace que todas las distribuciones sean normales. Solo lleva las variables a escalas comparables.

Atención a esta línea del notebook:

```python
X = df_train.fillna(X.mean())
```

Si `X` no fue definido antes, producirá `NameError`. La intención probablemente es usar las medias del propio dataframe:

```python
X = df_train.fillna(df_train.mean(numeric_only=True))
```

Comprender y corregir referencias de variables es parte importante de ejecutar notebooks críticamente.

## 6. Reducción dimensional con UMAP

UMAP proyecta datos de muchas dimensiones a dos o tres componentes. Intenta conservar principalmente relaciones locales: puntos cercanos en el espacio original deberían continuar cercanos.

```python
umap_reducer = umap.UMAP(
    n_components=2,
    min_dist=min_dist,
    n_neighbors=n_neighbours,
    metric='euclidean',
)
umap_result = umap_reducer.fit_transform(X_scaled)
```

- `n_neighbors` controla el equilibrio entre estructura local y más global.
- `min_dist` controla cuánto pueden compactarse los puntos en la proyección.
- `n_components` es el número de dimensiones resultantes.

Las distancias y formas de una visualización UMAP no deben interpretarse como una reproducción exacta del espacio original.

## 7. Clustering con HDBSCAN

HDBSCAN busca regiones densas y permite grupos de forma irregular. A diferencia de K-Means, no exige indicar el número exacto de clusters.

```python
clusterer = hdbscan.HDBSCAN(
    min_cluster_size=best_min_cluster_size,
    min_samples=best_min_samples,
    gen_min_span_tree=True,
)
cluster_labels = clusterer.fit_predict(umap_result)
```

- `min_cluster_size` fija el tamaño mínimo de un grupo estable.
- `min_samples` influye en cuán conservadora es la detección de densidad.
- La etiqueta `-1` representa ruido: puntos que el algoritmo no asigna con confianza.

Excluir el ruido puede facilitar el análisis de clusters, pero también oculta qué porcentaje de los datos quedó sin explicar.

## 8. Optimización con Optuna

Optuna propone hiperparámetros y maximiza una función objetivo:

```python
def objective(trial):
    mc = trial.suggest_int('min_cluster_size', 15, 500)
    ms = trial.suggest_int('min_samples', 15, 250)
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=mc,
        min_samples=ms,
        metric='euclidean',
        cluster_selection_method='eom',
        gen_min_span_tree=True,
    )
    labels = clusterer.fit_predict(umap_result)
    return clusterer.relative_validity_
```

El notebook penaliza soluciones con menos de 7 o más de 10 clusters, aunque el dataset contiene tres clases conocidas. Esto expresa una preferencia de diseño que conviene cuestionar: un cluster no tiene por qué equivaler exactamente a una clase, pero la penalización debe estar justificada por el objetivo del análisis.

## 9. Evaluación frente a las clases reales

Después del ajuste, las clases pueden servir como referencia externa. El notebook construye una matriz de confusión tras mapear clusters a predicciones.

```python
cm = confusion_matrix(df_metrics['class'], df_metrics['prediction'])
ConfusionMatrixDisplay(confusion_matrix=cm).plot()
```

Los identificadores de cluster son arbitrarios: el cluster `0` no corresponde automáticamente a la clase `1`. Hay que definir un mapeo, por ejemplo asignando a cada cluster su clase mayoritaria. Si varios clusters describen una misma clase, la matriz requiere una interpretación cuidadosa.

También son útiles métricas de clustering como silhouette, adjusted Rand index o normalized mutual information. Las dos últimas usan las clases reales solo para evaluación.

## 10. Código explicado: filtrar ruido

```python
valid_indices = cluster_labels != -1
X_valid = umap_result[valid_indices]
cluster_labels_valid = cluster_labels[valid_indices]
```

La expresión genera una máscara booleana. Solo conserva filas cuyo cluster no es `-1`. Antes de aceptar una puntuación conviene calcular la cobertura:

```python
coverage = valid_indices.mean()
```

Una solución con gran calidad interna pero cobertura muy baja puede no ser útil.

## 11. Puntos de atención

- No incluyas `target` o `class` en la matriz usada para entrenar.
- Ajusta el escalador únicamente con los datos que correspondan al análisis.
- Activa `random_state` en UMAP para comparaciones reproducibles.
- Reporta tanto número de clusters como proporción de ruido.
- No confundas clusters con clases: son conceptos distintos.
- Revisa el uso de `X` antes de definirlo en la imputación.
- Justifica la penalización de 7–10 clusters frente a las tres clases del dataset.

## 12. Ejercicios de estudio

1. Corrige la imputación y comprueba que no quedan valores nulos.
2. Ejecuta UMAP con `n_neighbors` igual a 5, 15 y 50.
3. Compara HDBSCAN sobre los datos escalados y sobre la proyección UMAP.
4. Calcula la proporción de ruido para cada configuración.
5. Cambia la función objetivo para favorecer tres clusters y explica el resultado.
6. Compara con K-Means usando `n_clusters=3`.
7. Calcula adjusted Rand index sin usar las etiquetas durante el entrenamiento.

## 13. Resumen

El pipeline es: explorar, limpiar, escalar, reducir dimensiones, agrupar y evaluar. En aprendizaje no supervisado no existe una única respuesta correcta; los hiperparámetros, la representación y la definición de calidad determinan qué estructura se descubre.
