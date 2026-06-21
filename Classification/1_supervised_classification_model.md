# Guía de estudio: clasificación supervisada con XGBoost

Documento asociado a `1_supervised_classification_model.ipynb`.

## 1. Qué aprenderás

Este notebook construye un modelo que predice si una persona gana más de 50 000 dólares al año. Al estudiarlo aprenderás a:

- formular una clasificación binaria supervisada;
- explorar variables numéricas y categóricas;
- preparar los datos para un algoritmo de árboles;
- separar entrenamiento y prueba;
- ajustar XGBoost mediante validación cruzada;
- interpretar una matriz de confusión y varias métricas.

Es **supervisado** porque cada observación tiene una etiqueta conocida. El modelo aprende una relación entre las características `X` y la etiqueta `y`.

## 2. Problema y conjunto de datos Adult

El dataset Adult de UCI contiene características como edad, educación, ocupación y situación familiar. La variable `income` indica uno de dos casos:

- `<=50K`: ingreso anual menor o igual a 50 000 dólares;
- `>50K`: ingreso anual superior a 50 000 dólares.

El notebook convierte estas categorías en números:

```python
target_mapper = {
    '<=50K': 0,
    '<=50K.': 0,
    '>50K': 1,
    '>50K.': 1,
}

df_train_raw['target'] = df_target_raw['income'].map(target_mapper)
```

El punto final presente en algunas etiquetas se debe a variantes del dataset. Ambas variantes deben representar la misma clase.

## 3. Dependencias y ejecución

El notebook utiliza `pandas`, `numpy`, `matplotlib`, `scikit-learn`, `xgboost`, `scikit-plot` y `ucimlrepo`.

Conviene crear un entorno virtual y ejecutar las celdas en orden. Las instrucciones `!pip install` modifican el entorno asociado al kernel de Jupyter. Tras instalarlas, reinicia el kernel si una importación no se reconoce.

La descarga desde UCI requiere conexión a Internet:

```python
from ucimlrepo import fetch_ucirepo

adult = fetch_ucirepo(id=2)
df_train_raw = adult.data.features
df_target_raw = adult.data.targets
```

## 4. Análisis exploratorio de datos

El EDA intenta responder tres preguntas:

1. ¿Qué distribución tienen las variables?
2. ¿Existen valores ausentes o categorías extrañas?
3. ¿Qué variables parecen relacionadas con el objetivo?

`describe()` resume las columnas numéricas y `corr(numeric_only=True)` calcula correlaciones lineales. Una correlación pequeña no implica que una variable sea inútil: XGBoost también aprende relaciones no lineales e interacciones.

La función `plot_cat_feat` agrupa una característica categórica y compara dos cantidades: el peso de cada categoría en el dataset y la proporción de clases dentro de ella. Esto ayuda a detectar categorías raras y categorías con fuerte relación con el objetivo.

## 5. Desbalance de clases

El notebook muestra que la clase `0` es mucho más frecuente que la clase `1`. Por eso, una exactitud alta puede ser engañosa. Un clasificador que predijera siempre la clase mayoritaria acertaría muchas veces sin detectar correctamente ingresos altos.

Antes de entrenar conviene estudiar:

```python
df_train_raw['target'].value_counts(normalize=True)
```

La salida representa proporciones. Si la clase positiva fuera el 24 %, predecir siempre `0` produciría aproximadamente 76 % de accuracy, pero recall positivo igual a cero.

## 6. Preparación y partición

El notebook divide los datos en 80 % para entrenamiento y 20 % para prueba:

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    train_size=0.8,
    test_size=0.2,
    random_state=0,
)
```

`random_state=0` hace reproducible la partición. En problemas desbalanceados suele ser recomendable añadir `stratify=y`, para conservar aproximadamente la proporción de clases en ambos subconjuntos.

La prueba debe mantenerse fuera del ajuste de hiperparámetros. Si se usa repetidamente para decidir cambios, deja de representar una evaluación imparcial.

## 7. Entrenamiento con XGBoost

XGBoost combina muchos árboles pequeños de forma secuencial. Cada árbol intenta corregir errores de los anteriores. El notebook usa la API nativa y convierte los datos en `DMatrix`:

```python
xgtrain = xgb.DMatrix(X_train.values, y_train.values)

xgb_model = xgb.train(
    params=param,
    dtrain=xgtrain,
    num_boost_round=num_round,
    evals=evallist,
)
```

`DMatrix` es la estructura optimizada de XGBoost. `params` controla, entre otros aspectos, profundidad, tasa de aprendizaje, muestreo y objetivo. `num_boost_round` define cuántos árboles se añaden.

El notebook implementa `RandGridsearchCV`: elige combinaciones aleatorias y evalúa cada una con `xgb.cv`. La validación cruzada divide el entrenamiento en varios pliegues y reduce la dependencia de una única partición.

```python
cv_model = xgb.cv(sub_params, xgtrain, num_round, cross_val, seed)
best_auc = cv_model['test-auc-mean'].max()
```

Seleccionar por ROC-AUC es razonable cuando importa el ordenamiento de probabilidades y existe desbalance.

## 8. Métricas e interpretación

- **Accuracy:** proporción total de aciertos. Puede ocultar fallos en la clase minoritaria.
- **Precision:** de todas las predicciones positivas, cuántas son correctas.
- **Recall:** de todos los positivos reales, cuántos detectó el modelo.
- **F1:** media armónica de precision y recall. Es útil, aunque el notebook no la calcula.
- **ROC-AUC:** capacidad de asignar mayor puntuación a positivos que a negativos a través de todos los umbrales.

El notebook calcula:

```python
print(accuracy_score(y_true_test, y_pred_test))
print(precision_score(y_true_test, y_pred_test))
print(recall_score(y_true_test, y_pred_test))
print(roc_auc_score(y_true_test, y_pred_test_proba))
```

Para ROC-AUC deben usarse probabilidades o puntuaciones, no las clases ya umbralizadas. La matriz de confusión permite ver verdaderos positivos, verdaderos negativos, falsos positivos y falsos negativos.

## 9. Código explicado: de probabilidad a clase

Un modelo binario suele producir una probabilidad. Después se aplica un umbral:

```python
y_pred = (y_pred_proba >= 0.5).astype(int)
```

El umbral `0.5` no siempre es óptimo. Bajarlo normalmente aumenta el recall y reduce la precision; subirlo produce el efecto contrario. La decisión correcta depende del coste real de cada tipo de error.

## 10. Puntos de atención

- No hagas transformaciones usando estadísticas calculadas sobre el conjunto de prueba.
- Comprueba si existen valores `?`, categorías raras o datos ausentes.
- La asociación observada en el EDA no demuestra causalidad.
- Compara el modelo con una línea base simple.
- El notebook importa métricas concretas, pero no calcula F1; puedes añadirla como ejercicio.
- Revisa que `y_pred_test_proba` corresponda a la probabilidad de la clase positiva.

## 11. Ejercicios de estudio

1. Añade `stratify=y` a `train_test_split` y compara las proporciones.
2. Calcula F1 con `f1_score` y explica cuándo resulta más informativo que accuracy.
3. Prueba umbrales `0.3`, `0.5` y `0.7`; construye una tabla de precision y recall.
4. Compara XGBoost con una regresión logística como línea base.
5. Reduce `max_depth` y explica cómo cambia el riesgo de sobreajuste.
6. Identifica qué falsos negativos serían más costosos en una aplicación real.

## 12. Resumen

El flujo completo es: obtener datos etiquetados, explorar, limpiar, separar, transformar, ajustar con validación cruzada y evaluar sobre datos no vistos. La idea central no es maximizar una única métrica, sino elegir una evaluación coherente con el desbalance y el objetivo del problema.
