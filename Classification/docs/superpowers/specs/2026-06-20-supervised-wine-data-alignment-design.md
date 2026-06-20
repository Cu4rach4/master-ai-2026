# Diseño: alineación del modelo supervisado de Wine

## Objetivo

Corregir `3_supervised_wine_classification_model.ipynb` para que parta de la misma tabla clasificada que prepara `2_unsupervised_classification_model.ipynb`. El notebook será independiente y entrenará una clasificación multiclase convencional con XGBoost.

## Preparación de los datos

El notebook descargará Wine mediante `fetch_ucirepo(id=109)` y reproducirá explícitamente estas operaciones del notebook 2:

```python
df_train_raw = wine.data.features.copy()
df_target_raw = wine.data.targets.copy()
df_train_raw['target'] = df_target_raw['class']
df_train = df_train_raw.copy()
```

La tabla resultante tendrá 178 observaciones, 13 características químicas y la columna `target`. Se mostrarán y validarán esas dimensiones antes de dividir los datos.

`X` contendrá las 13 características de `df_train` y `y` contendrá `target`. Las etiquetas reales de UCI serán, por tanto, el objetivo del aprendizaje supervisado.

## Modelo y flujo de evaluación

Se conservará XGBoost con el objetivo multiclase `multi:softprob`, la codificación consecutiva de las tres clases, la división estratificada en entrenamiento y prueba, la validación cruzada para seleccionar hiperparámetros y la evaluación final sobre el conjunto de prueba.

El notebook mostrará las dimensiones de la tabla completa y de cada partición. También comprobará que la suma de las filas de entrenamiento y prueba sea igual a las 178 observaciones iniciales. Esto explicará por qué cada partición contiene menos valores sin implicar que se haya cambiado o reducido el dataset.

## Relación con el notebook no supervisado

UMAP y HDBSCAN no se importarán ni se ejecutarán en el notebook 3. Se aclarará únicamente que pertenecen al análisis no supervisado alternativo del notebook 2 y que no generan el `target` del modelo supervisado.

## Documentación

Se creará `3_supervised_wine_classification_model.md`, con estructura de guía de estudio similar a `2_unsupervised_classification_model.md`. Explicará la construcción de `df_train`, la separación entre características y objetivo, la partición, XGBoost, la validación cruzada, las métricas y la diferencia conceptual respecto del enfoque no supervisado.

## Verificación

Se comprobará que:

1. el notebook sea JSON válido y sus celdas de código compilen;
2. use `df_train_raw`, `df_target_raw`, `df_train`, `X` e `y` según el flujo acordado;
3. mantenga las 178 observaciones antes de la partición;
4. no contenga imports ni ejecuciones de UMAP o HDBSCAN;
5. XGBoost se entrene con `target` y produzca tres clases;
6. el notebook no almacene salidas ni contadores de ejecución;
7. la guía Markdown coincida con el código final.
