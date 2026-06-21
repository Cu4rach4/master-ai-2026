# Gitignore y guías de estudio para notebooks Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Crear un `.gitignore` global y cuatro guías Markdown para comprender y estudiar cada notebook del proyecto.

**Architecture:** La exclusión de artefactos se centraliza en la raíz. Cada notebook conserva una guía independiente en su carpeta, con el mismo nombre base y contenido derivado de sus celdas.

**Tech Stack:** Git, Markdown, Python y Jupyter Notebook.

---

## Estructura de archivos

- Crear `.gitignore`: reglas para Python, Jupyter y artefactos locales.
- Crear `Classification/1_supervised_classification_model.md`: Adult, XGBoost y evaluación supervisada.
- Crear `Classification/2_unsupervised_classification_model.md`: Wine, UMAP, HDBSCAN y Optuna.
- Crear `ML/1_manual_neural_network_model.md`: neurona logística manual sobre MNIST.
- Crear `ML/1_red_neuronal_desde_cero.md`: neurona y MLP con PyTorch.
- No modificar los `.ipynb` ni `ML/1 - Diapositivas_Tema2_Clase2.pdf`.

### Task 1: `.gitignore` global

**Files:**
- Create: `.gitignore`

- [x] **Step 1: Crear reglas explícitas**

```gitignore
# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
build/
dist/
*.egg-info/
.eggs/

# Entornos virtuales
.venv/
venv/
env/
ENV/

# Jupyter
.ipynb_checkpoints/

# Pruebas y herramientas
.pytest_cache/
.mypy_cache/
.ruff_cache/
.coverage
htmlcov/

# IDE y sistema operativo
.idea/
.vscode/
.DS_Store
Thumbs.db

# Configuración local y secretos
.env
.env.*
!.env.example

# Artefactos generados
*.log
datos/
data/
models/
checkpoints/
*.pt
*.pth
*.h5
*.keras
```

- [x] **Step 2: Verificar reglas positivas y negativas**

Run:

```bash
git check-ignore -v Classification/__pycache__/x.pyc ML/.ipynb_checkpoints/prueba.ipynb ML/datos/mnist.pt
git check-ignore -q Classification/1_supervised_classification_model.ipynb; test $? -eq 1
```

Expected: los artefactos muestran sus reglas y el notebook fuente no está ignorado.

### Task 2: Guías de clasificación

**Files:**
- Create: `Classification/1_supervised_classification_model.md`
- Create: `Classification/2_unsupervised_classification_model.md`

- [x] **Step 1: Escribir la guía supervisada**

Crear las secciones `Qué aprenderás`, `Problema y datos Adult`, `Dependencias`, `EDA`, `Preprocesamiento`, `XGBoost`, `Métricas`, `Código explicado`, `Puntos de atención`, `Ejercicios` y `Resumen`.

Explicar el mapeo `<=50K -> 0` y `>50K -> 1`, el desbalance, la partición de datos y las métricas accuracy, precision, recall, F1 y ROC-AUC. Incluir fragmentos reales de `target_mapper`, `plot_cat_feat` y del entrenamiento y evaluación.

- [x] **Step 2: Escribir la guía no supervisada**

Crear las secciones `Qué aprenderás`, `Problema y datos Wine`, `Dependencias`, `EDA`, `Escalado`, `UMAP`, `HDBSCAN`, `Optuna`, `Evaluación`, `Código explicado`, `Puntos de atención`, `Ejercicios` y `Resumen`.

Explicar que las etiquetas no entrenan el clustering, por qué se estandariza, qué preserva UMAP, cómo HDBSCAN trata el ruido y cómo Optuna explora hiperparámetros. Incluir fragmentos reales de esas etapas.

- [x] **Step 3: Validar estructura**

Run:

```bash
test -f Classification/1_supervised_classification_model.md
test -f Classification/2_unsupervised_classification_model.md
rg -n '^## .*Qué aprenderás|^## .*Código explicado|^## .*Ejercicios|^## .*Resumen' Classification/*.md
```

Expected: existen ambas guías y cada una contiene las cuatro secciones pedagógicas verificadas.

### Task 3: Guías de redes neuronales

**Files:**
- Create: `ML/1_manual_neural_network_model.md`
- Create: `ML/1_red_neuronal_desde_cero.md`

- [x] **Step 1: Escribir la guía del modelo manual**

Crear secciones para objetivos, MNIST binario, dependencias, vectorización, sigmoide, forward, coste, gradientes, predicción, métricas, comparación `0 vs 1` y `5 vs 6`, código explicado, puntos de atención, ejercicios y resumen.

Explicar las dimensiones de `X`, `w` y `b`, `propagate`, `gradient_descent` y `predict`. Aclarar que es una neurona logística y analizar la nomenclatura potencialmente confusa de TP/TN.

- [x] **Step 2: Escribir la guía de PyTorch**

Crear secciones para objetivos, compatibilidad, tensores, dispositivo, MNIST, neurona artificial, las cuatro fases del aprendizaje, evaluación, `5 vs 6`, MLP, código explicado, puntos de atención, ejercicios y resumen.

Explicar CUDA/MPS/CPU, `requires_grad`, forward, loss, backward, actualización con `torch.no_grad()` y `Linear -> ReLU -> Linear`. Contrastar una neurona con una MLP.

- [x] **Step 3: Validar estructura**

Run:

```bash
test -f ML/1_manual_neural_network_model.md
test -f ML/1_red_neuronal_desde_cero.md
rg -n '^## .*Qué aprenderás|^## .*Código explicado|^## .*Ejercicios|^## .*Resumen' ML/*.md
```

Expected: existen ambas guías y cada una contiene las cuatro secciones pedagógicas verificadas.

### Task 4: Verificación integral

**Files:**
- Verify: `.gitignore`, `Classification/*.md`, `ML/*.md`
- Verify unchanged: `Classification/*.ipynb`, `ML/*.ipynb`, `ML/1 - Diapositivas_Tema2_Clase2.pdf`

- [x] **Step 1: Comprobar correspondencia uno a uno**

Run:

```bash
python3 - <<'PY'
from pathlib import Path
notebooks = sorted(Path('.').glob('*/*.ipynb'))
guides = sorted(Path('.').glob('*/*.md'))
expected = {p.with_suffix('.md') for p in notebooks}
actual = set(guides)
assert actual == expected, (expected - actual, actual - expected)
assert len(notebooks) == 4
print('OK: 4 notebooks y 4 guías asociadas')
PY
```

Expected: `OK: 4 notebooks y 4 guías asociadas`.

- [x] **Step 2: Revisar Markdown y fragmentos Python**

Run:

```bash
rg --files-without-match '^# ' Classification/*.md ML/*.md
rg --files-without-match '```python' Classification/*.md ML/*.md
rg --files-without-match '^## .*Ejercicios' Classification/*.md ML/*.md
git diff --check
```

Expected: los tres primeros comandos no listan archivos y `git diff --check` no informa errores.

- [x] **Step 3: Confirmar archivos originales intactos**

Run: `git status --short`

Expected: no hay marcas de modificación sobre notebooks ni PDF.

- [x] **Step 4: Dejar la implementación sin commit, según indicó el usuario**

No ejecutar `git add` ni `git commit`; el usuario registrará los cambios posteriormente.
