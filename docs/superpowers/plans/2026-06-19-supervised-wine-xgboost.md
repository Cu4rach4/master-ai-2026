# Supervised Wine XGBoost Notebook Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Crear un tercer notebook ejecutable que clasifique de forma supervisada las tres clases del dataset Wine mediante la API nativa de XGBoost.

**Architecture:** El notebook será autocontenido: descarga y valida Wine, divide los datos de forma estratificada, prepara las etiquetas, selecciona hiperparámetros con validación cruzada y evalúa el modelo final sobre prueba. Las comprobaciones estructurales se ejecutarán antes de la prueba integral para distinguir errores del notebook de dependencias o red no disponibles.

**Tech Stack:** Jupyter Notebook, Python, pandas, NumPy, Matplotlib, scikit-learn, XGBoost, ucimlrepo.

---

## File Structure

- Create: `Classification/3_supervised_wine_classification_model.ipynb` — material docente y pipeline supervisado.
- Reference only: `Classification/1_supervised_classification_model.ipynb` — patrón de API nativa de XGBoost.
- Reference only: `Classification/2_unsupervised_classification_model.ipynb` — dataset y comparación conceptual.

### Task 1: Establecer la prueba estructural inicial

**Files:**
- Test target: `Classification/3_supervised_wine_classification_model.ipynb`

- [ ] **Step 1: Ejecutar una comprobación que falle porque el notebook no existe**

```bash
python - <<'PY'
from pathlib import Path
path = Path('Classification/3_supervised_wine_classification_model.ipynb')
assert path.exists(), f'Falta {path}'
PY
```

Expected: `AssertionError: Falta Classification/3_supervised_wine_classification_model.ipynb`.

- [ ] **Step 2: Confirmar que los dos notebooks de referencia existen**

```bash
test -f Classification/1_supervised_classification_model.ipynb
test -f Classification/2_unsupervised_classification_model.ipynb
```

Expected: ambos comandos terminan con exit code 0.

### Task 2: Crear el notebook supervisado

**Files:**
- Create: `Classification/3_supervised_wine_classification_model.ipynb`

- [ ] **Step 1: Crear un notebook nbformat 4 sin outputs ni contadores**

Las primeras celdas explicarán el objetivo, las diferencias entre aprendizaje supervisado y no supervisado y las dependencias. Las importaciones y constantes serán:

```python
# %pip install -q ucimlrepo xgboost scikit-learn pandas numpy matplotlib
import warnings
warnings.filterwarnings('ignore', category=FutureWarning)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, classification_report,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import ParameterGrid, train_test_split
from sklearn.preprocessing import LabelEncoder, label_binarize
from ucimlrepo import fetch_ucirepo

RANDOM_STATE = 42
TEST_SIZE = 0.20
```

La carga y validación usarán:

```python
wine = fetch_ucirepo(id=109)
X = wine.data.features.copy()
y_original = wine.data.targets.squeeze().copy()

if y_original.name != 'Cultivar':
    raise ValueError(f"Se esperaba la etiqueta 'Cultivar', se obtuvo {y_original.name!r}")
if y_original.nunique() != 3:
    raise ValueError(f'Se esperaban 3 clases, se encontraron {y_original.nunique()}')
if not all(pd.api.types.is_numeric_dtype(X[column]) for column in X.columns):
    raise TypeError('Todas las características de Wine deben ser numéricas')
```

El EDA mostrará dimensiones, tipos, estadísticos, nulos, distribución de clases y gráficos de barras. La preparación supervisada será:

```python
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y_original)
class_names = [str(value) for value in label_encoder.classes_]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y,
)
train_medians = X_train.median(numeric_only=True)
X_train = X_train.fillna(train_medians)
X_test = X_test.fillna(train_medians)
if X_train.isna().any().any() or X_test.isna().any().any():
    raise ValueError('Persisten valores ausentes después de la imputación')
```

La selección construirá `DMatrix`, recorrerá una cuadrícula acotada y elegirá por menor `test-mlogloss-mean`:

```python
dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=list(X.columns))
dtest = xgb.DMatrix(X_test, label=y_test, feature_names=list(X.columns))

base_params = {
    'objective': 'multi:softprob',
    'num_class': len(class_names),
    'eval_metric': 'mlogloss',
    'tree_method': 'hist',
    'seed': RANDOM_STATE,
    'nthread': 1,
}
param_grid = {
    'max_depth': [2, 3, 4],
    'eta': [0.03, 0.10],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0],
}

cv_results = []
for candidate in ParameterGrid(param_grid):
    params = {**base_params, **candidate}
    history = xgb.cv(
        params=params, dtrain=dtrain, num_boost_round=300, nfold=5,
        stratified=True, early_stopping_rounds=20, seed=RANDOM_STATE,
        verbose_eval=False,
    )
    best_iteration = int(history['test-mlogloss-mean'].idxmin()) + 1
    cv_results.append({
        **candidate,
        'best_iteration': best_iteration,
        'cv_mlogloss': float(history['test-mlogloss-mean'].min()),
    })

cv_results = pd.DataFrame(cv_results).sort_values('cv_mlogloss').reset_index(drop=True)
best_config = cv_results.iloc[0].to_dict()
best_iteration = int(best_config.pop('best_iteration'))
best_config.pop('cv_mlogloss')
best_params = {**base_params, **best_config}
```

El entrenamiento y las validaciones probabilísticas serán:

```python
model = xgb.train(
    params=best_params, dtrain=dtrain, num_boost_round=best_iteration,
    evals=[(dtrain, 'train')], verbose_eval=False,
)
y_proba = model.predict(dtest)
if y_proba.shape != (len(y_test), len(class_names)):
    raise ValueError(f'Forma de probabilidades inesperada: {y_proba.shape}')
if not np.allclose(y_proba.sum(axis=1), 1.0, atol=1e-6):
    raise ValueError('Las probabilidades de cada observación no suman uno')
y_pred = np.argmax(y_proba, axis=1)
```

La evaluación calculará:

```python
y_test_bin = label_binarize(y_test, classes=np.arange(len(class_names)))
metrics = pd.Series({
    'accuracy': accuracy_score(y_test, y_pred),
    'precision_macro': precision_score(y_test, y_pred, average='macro'),
    'recall_macro': recall_score(y_test, y_pred, average='macro'),
    'f1_macro': f1_score(y_test, y_pred, average='macro'),
    'roc_auc_ovr_macro': roc_auc_score(
        y_test_bin, y_proba, multi_class='ovr', average='macro'
    ),
})
display(metrics.to_frame('valor'))
print(classification_report(y_test, y_pred, target_names=class_names, digits=3))
```

Las celdas finales dibujarán `ConfusionMatrixDisplay` y la importancia `gain` mediante `model.get_score(importance_type='gain')`. El Markdown final comparará XGBoost con UMAP/HDBSCAN y aclarará que sus objetivos y métricas no son equivalentes.

- [ ] **Step 2: Confirmar que cada celda de código contiene campos limpios**

```json
"execution_count": null,
"outputs": []
```

- [ ] **Step 3: Commit del notebook inicial**

```bash
git add Classification/3_supervised_wine_classification_model.ipynb
git commit -m "feat: add supervised Wine XGBoost notebook"
```

### Task 3: Verificar estructura, compilación y requisitos

**Files:**
- Test: `Classification/3_supervised_wine_classification_model.ipynb`

- [ ] **Step 1: Ejecutar la validación estructural completa**

```bash
python - <<'PY'
import ast
import json
from pathlib import Path

path = Path('Classification/3_supervised_wine_classification_model.ipynb')
notebook = json.loads(path.read_text(encoding='utf-8'))
assert notebook['nbformat'] == 4
assert notebook['cells']
code_cells = [cell for cell in notebook['cells'] if cell['cell_type'] == 'code']
assert code_cells

for index, cell in enumerate(code_cells):
    assert cell['execution_count'] is None, index
    assert cell['outputs'] == [], index
    compile(''.join(cell['source']), f'{path}:cell-{index}', 'exec', flags=ast.PyCF_ONLY_AST)

all_source = '\n'.join(''.join(cell['source']) for cell in notebook['cells'])
required = [
    'fetch_ucirepo(id=109)', "objective': 'multi:softprob'",
    "'num_class': len(class_names)", 'stratify=y', 'xgb.cv(',
    'stratified=True', 'xgb.train(', 'precision_macro', 'recall_macro',
    'f1_macro', 'roc_auc_ovr_macro', 'ConfusionMatrixDisplay',
    "importance_type='gain'", 'HDBSCAN',
]
missing = [fragment for fragment in required if fragment not in all_source]
assert not missing, f'Faltan requisitos: {missing}'
print(f'OK: {len(notebook["cells"])} celdas; {len(code_cells)} celdas de código compiladas')
PY
```

Expected: `OK: ... celdas; ... celdas de código compiladas`.

- [ ] **Step 2: Confirmar que los notebooks existentes no fueron modificados**

```bash
git status --short Classification/1_supervised_classification_model.ipynb Classification/2_unsupervised_classification_model.ipynb
```

Expected: sin salida.

### Task 4: Ejecutar integralmente el notebook

**Files:**
- Verify: `Classification/3_supervised_wine_classification_model.ipynb`

- [ ] **Step 1: Comprobar dependencias sin modificar el entorno**

```bash
python - <<'PY'
import importlib.util
required = ['nbclient', 'nbformat', 'pandas', 'numpy', 'matplotlib', 'sklearn', 'xgboost', 'ucimlrepo']
missing = [name for name in required if importlib.util.find_spec(name) is None]
assert not missing, f'Dependencias ausentes: {missing}'
print('Dependencias disponibles')
PY
```

Expected: `Dependencias disponibles`. Si faltan paquetes, reportarlos sin instalar automáticamente.

- [ ] **Step 2: Ejecutar en memoria para conservar limpio el entregable**

```bash
python - <<'PY'
from pathlib import Path
import nbformat
from nbclient import NotebookClient

source = Path('Classification/3_supervised_wine_classification_model.ipynb')
notebook = nbformat.read(source, as_version=4)
NotebookClient(
    notebook, timeout=600, kernel_name='python3',
    resources={'metadata': {'path': str(source.parent)}},
).execute()
print('Notebook ejecutado completamente')
PY
```

Expected: `Notebook ejecutado completamente`. Si UCI falla por red, conservar las pruebas estructurales y documentar el límite.

- [ ] **Step 3: Revisar limpieza y estado final**

```bash
git diff --check
git status --short
git log -2 --oneline
```

Expected: sin errores de whitespace y únicamente archivos previstos en el estado.

- [ ] **Step 4: Commit de correcciones si fueron necesarias**

```bash
git add Classification/3_supervised_wine_classification_model.ipynb
git commit -m "fix: validate supervised Wine notebook execution"
```

Omitir este commit si no hubo cambios reales tras la ejecución.

