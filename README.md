# Los Guardianes del Bosque

**Asignatura:** Técnicas Avanzadas de Predicción en Negocios  
**Pregunta:** cuando se detecta un incendio en la Comunitat Valenciana, ¿cuántas hectáreas acabará quemando?

## Estructura

```
.
├── README.md
├── environment.yml       ← entorno conda (alternativa a venv)
├── requirements.txt
├── data/                 ← datos crudos y corte entrenamiento/prueba
├── notebooks/
│   ├── 01_eda.ipynb          Hito semana 5
│   ├── 02_base.ipynb         Hito semana 7
│   ├── 03_ensambles.ipynb    Hito semana 9
│   ├── 04_svm.ipynb          SVM (tema 5 / revisión)
│   └── 05_redes.ipynb        Redes + conclusión (entrega final)
├── hitos/
│   └── S02_viabilidad.md     Hito semana 2 (ficha, sin código)
├── memoria/                  Borrador; el PDF final (memoria.pdf) va en la raíz
└── registro_ia/              Conversaciones exportadas + resumen de uso de IA
```

## Entorno

Con **venv** (recomendado si no usáis conda):

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
pip install -r requirements.txt
```

Con **conda**:

```bash
conda env create -f environment.yml
conda activate guardianes-bosque
```

Kernel de Jupyter: el del entorno activo (`ipykernel`).

## Cómo ejecutar (orden)

1. Abrir los cuadernos desde la carpeta `notebooks/` (las rutas usan `../data/...`).
2. `01_eda.ipynb` — exploración y **congela** `data/entrenamiento.csv` y `data/test.csv`.
3. `02_base.ipynb` — recta + nulo, RMSE en log(1 + ha), CV en entrenamiento.
4. `03_ensambles.ipynb` — random forest, XGBoost, Shapley; validación por años.
5. `04_svm.ipynb` — SVM RBF frente a los mismos modelos.
6. `05_redes.ipynb` — redes Keras y conclusión del modelo elegido.

El conjunto de prueba (2020–2023) no se usa para elegir hiperparámetros. Se mide una vez al final de cada comparación.

## Modelo de referencia (hectáreas)

XGBoost restringido de la sección 9 de `03_ensambles` / `05_redes`: tasa 0,08, profundidad 2, mínimo 10 incendios por hoja. En test 2020–2023: RMSE ≈ 0,799 (R² ≈ 0,225). Ni la SVM ni la red lo mejoran.

## Hitos del curso

| Semana | Entrega en este repo |
|---|---|
| 2 | `hitos/S02_viabilidad.md` |
| 5 | `notebooks/01_eda.ipynb` |
| 7 | `notebooks/02_base.ipynb` |
| 9 | `notebooks/03_ensambles.ipynb` |
| 11 | Tabla en `03`/`04`, `memoria/memoria_borrador.md`, `registro_ia/` |
| 14 | Repo completo + `memoria.pdf` + defensa oral |

## Datos

- `data/egif_aemet_unido.csv` — EGIF + AEMET (fichero de trabajo).
- `data/aemet_diarios_cv.csv`, `data/aemet_estaciones_cv.csv` — series y estaciones AEMET de apoyo.
- `data/entrenamiento.csv`, `data/test.csv` — corte temporal escrito por `01_eda`.
