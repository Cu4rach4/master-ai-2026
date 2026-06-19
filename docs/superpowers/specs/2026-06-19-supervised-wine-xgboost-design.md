# Diseño: clasificación supervisada de Wine con XGBoost

## Objetivo

Crear un tercer notebook en `Classification` que use el mismo dataset Wine del notebook no supervisado, pero formule el problema como una clasificación supervisada multiclase. El modelo será XGBoost para facilitar su comparación con el primer notebook supervisado.

## Entregable

El archivo principal será `Classification/3_supervised_wine_classification_model.ipynb`. Los dos notebooks existentes se conservarán sin cambios.

El notebook estará escrito en español, combinará explicaciones Markdown con celdas de código ejecutables y no almacenará salidas de ejecuciones previas.

## Flujo de datos

1. Cargar Wine desde UCI mediante `fetch_ucirepo(id=109)`.
2. Separar las características químicas de la etiqueta `class`, que identifica el cultivar.
3. Comprobar dimensiones, tipos, valores ausentes y distribución de las tres clases.
4. Convertir las etiquetas a los índices `0`, `1` y `2` requeridos por el objetivo multiclase de XGBoost, conservando un mapeo legible a las clases originales.
5. Dividir los datos en entrenamiento y prueba con estratificación y una semilla fija.
6. Aplicar cualquier imputación necesaria usando solo estadísticas aprendidas del entrenamiento. No se requiere escalado para el modelo basado en árboles.
7. Crear estructuras `DMatrix` y ajustar XGBoost con `objective='multi:softprob'` y `num_class=3`.
8. Seleccionar el número de rondas y los hiperparámetros mediante validación cruzada sobre el conjunto de entrenamiento.
9. Evaluar una sola vez sobre el conjunto de prueba.

## Modelo y validación

Se usará la API nativa de XGBoost, como en `1_supervised_classification_model.ipynb`, para conservar la comparabilidad conceptual: `DMatrix`, `xgb.cv` y `xgb.train`.

La validación cruzada será estratificada y reproducible. El criterio principal de selección será `mlogloss`; el conjunto de prueba no participará en la selección. La búsqueda se mantendrá acotada para que el notebook resulte razonable en un entorno docente.

## Evaluación

El notebook informará:

- accuracy;
- precision macro;
- recall macro;
- F1 macro;
- ROC-AUC multiclase con estrategia one-vs-rest;
- matriz de confusión con las etiquetas originales;
- informe de clasificación por clase;
- importancia de características de XGBoost.

Las probabilidades producidas por `multi:softprob` se convertirán en clase mediante `argmax`. Se comprobará que la matriz de probabilidades tenga una columna por clase y que cada fila sume aproximadamente uno.

## Comparación didáctica

La conclusión explicará la diferencia respecto de `2_unsupervised_classification_model.ipynb`: XGBoost usa las clases durante el entrenamiento y optimiza el error predictivo; UMAP y HDBSCAN intentan descubrir estructura sin utilizar las etiquetas. No se presentarán sus métricas como equivalentes directos.

## Manejo de errores y reproducibilidad

- Se validará que la etiqueta exista y contenga exactamente tres clases.
- Se comprobarán valores ausentes antes del entrenamiento.
- Todas las particiones y operaciones aleatorias usarán semillas fijas.
- Las dependencias necesarias quedarán indicadas en una celda inicial.
- La descarga de UCI se describirá como una operación que requiere conexión a Internet.

## Verificación

Antes de entregar se verificará:

1. que el archivo sea JSON válido y cumpla la estructura de un notebook Jupyter;
2. que las celdas de código compilen;
3. que no existan salidas ni contadores de ejecución almacenados;
4. que el flujo use las etiquetas para entrenar y sea inequívocamente supervisado;
5. que, si el entorno dispone de las dependencias y acceso al dataset, el notebook se ejecute de principio a fin.
