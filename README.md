# Los Guardianes del Bosque

**Asignatura:** Técnicas Avanzadas de Predicción en Negocios  
**Grupo:** Los Guardianes del Bosque  
**Ámbito:** incendios forestales en la Comunitat Valenciana (Alicante, Castellón y Valencia)

## De qué va el proyecto

Cuando se detecta un incendio, la superficie final aún no se conoce. La pregunta de negocio es:

> ¿Cuántas hectáreas acabará quemando?

A partir de esa predicción (y de la probabilidad de que el fuego pase de 1 ha o de 5 ha) se decide una acción: **inspección**, **prealerta** o **refuerzo preventivo**. El coste de una falsa alarma se pone frente al de no anticipar un incendio grande.

Solo usamos información disponible al detectar el fuego. No entran superficies desglosadas, municipios afectados ni horas de llegada, control o extinción: eso ya es el resultado, no el punto de partida.

## Datos

Los partes de la Estadística General de Incendios Forestales (EGIF) unidos a la meteorología diaria de AEMET. Hasta 2009 solo ~25 % de los incendios tienen observación de estación ese día; desde 2010, ~93 %. Por eso el análisis usa **2010–2023**.

| Conjunto | Años | Incendios |
|---|---|---:|
| Entrenamiento | 2010–2019 | 3 713 |
| Test | 2020–2023 | 880 |

El corte es **temporal**: el modelo se usará con incendios futuros. El test no entra en la elección de hiperparámetros; se mide una vez al final.

La superficie está muy concentrada en conatos (mediana 0,10 ha; ~82 % por debajo de 1 ha) y tiene una cola de incendios enormes (media ~23 ha). Un modelo sobre hectáreas en bruto lo decidirían unos pocos casos extremos. Por eso la respuesta es **log(1 + ha)** y el error es el **RMSE** en esa escala. El `+1` evita que valores casi cero rompan el logaritmo.

### Qué entra y qué no

**Entran:** temperatura máxima, precipitación, humedad y viento de la estación AEMET más cercana ese día; distancia a la estación; días desde la última lluvia; provincia; comarca; coordenadas del punto de inicio; nivel de peligro; tipo(s) de combustible (primer grupo, indicadores por tipo y número de tipos).

**No entran:** superficie desglosada, municipios afectados, tiempos de extinción, ni el tiempo anotado en el propio parte (a veces se mide más de una hora después de la detección).

Los huecos numéricos se imputan con la media **dentro** del `Pipeline`, para que el test no intervenga en ese cálculo.

## Cómo se elige el modelo

Misma pregunta, mismas columnas y misma división en todos los cuadernos. La validación aparta **años enteros** de 2010–2019 (`GroupKFold` / `StratifiedGroupKFold`), para no predecir un incendio de agosto con otro del mismo mes. El error típico es la desviación típica de los pliegues dividida entre √5: una mejora más pequeña que ese margen puede ser ruido.

Cada hito **arrastra** el contenido anterior y añade lo nuevo (así lo pide el curso):

| Cuaderno | Qué aporta |
|---|---|
| `01_eda` | Exploración, limpieza y corte train/test congelado |
| `02_base` | Modelo nulo + regresión lineal |
| `03_ensambles` | Random forest, XGBoost, Shapley; validación por años |
| `04_svm` | SVM con núcleo RBF frente a los mismos modelos |
| `05_redes` | Redes Keras, decisión de negocio (alerta) y conclusión |

## Resultados (hectáreas)

RMSE y R² en log(1 + ha), test 2020–2023:

| Modelo | RMSE test | R² test |
|---|---:|---:|
| Nulo (mediana) | 0,944 | −0,082 |
| Regresión lineal | 0,867 | 0,087 |
| Ridge (`alpha` 100) | 0,860 | 0,103 |
| Random forest restringido | 0,817 | 0,190 |
| SVM (núcleo RBF) | 0,868 | — |
| Red neuronal (200, 200) | 0,829 | 0,167 |
| **XGBoost restringido** | **0,799** | **0,225** |

**Modelo que nos quedamos para el tamaño:** XGBoost con tasa 0,08, profundidad 2 y al menos 10 incendios por hoja. Baja el RMSE de la recta de 0,867 a 0,799 y explica el 22,5 % de las diferencias. Ni la SVM ni la red lo mejoran.

Hay señal en el tiempo, el lugar, el peligro y el combustible, pero no basta para acertar el número exacto: al detectar el fuego faltan el relieve, la hora y cuándo llegan los medios.

## Decisión de negocio (alerta)

Para actuar no hace falta solo el número de hectáreas. Se estima la **probabilidad** de pasar de 1 ha (o de 5 ha) con una **regresión logística** (el bosque y XGBoost no mejoran esa alerta). Sobre esa probabilidad se elige un **corte** con costes:

- falsa alarma (avisar y el incendio se queda pequeño) → coste 1;
- no anticipar un grande → coste 4, 9 o 19 (se prueba porque el coste real no se conoce).

Ese corte se traduce en tres acciones: **inspección**, **prealerta** o **refuerzo preventivo**. El detalle está al final de `05_redes.ipynb` (§12–13).

## Límites

- El test son solo cuatro años; dos incendios concentran casi toda la superficie quemada de ese periodo.
- El RMSE en log(1 + ha) no dice cuántas hectáreas totales habrá en una campaña.
- El nivel de peligro falta en ~36 % del entrenamiento y en ninguno del test.
- Algunas estaciones están a decenas de kilómetros del punto de inicio; la distancia entra en el modelo, pero no sustituye una medición en el monte.
- El umbral de alerta habría que acordarlo con quien gestiona los medios y revisarlo cada temporada.

## Estructura del repositorio

```
.
├── README.md
├── environment.yml          entorno conda (alternativa a venv)
├── requirements.txt
├── data/
│   ├── egif_aemet_unido.csv           fichero de trabajo (EGIF + AEMET)
│   ├── aemet_diarios_cv.csv           series diarias AEMET (apoyo)
│   ├── aemet_estaciones_cv.csv        estaciones
│   ├── entrenamiento.csv              corte 2010–2019 (lo escribe 01_eda)
│   └── test.csv                       corte 2020–2023 (lo escribe 01_eda)
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_base.ipynb
│   ├── 03_ensambles.ipynb
│   ├── 04_svm.ipynb
│   └── 05_redes.ipynb                 redes + alerta + conclusión del proyecto
├── hitos/
│   └── S02_viabilidad.md              ficha semana 2 (sin código)
├── memoria/                           borrador; el PDF final (memoria.pdf) va en la raíz
├── registro_ia/                       uso de IA declarado y exportaciones
└── demo/                              web interactiva (FastAPI + Hugging Face Spaces)
```

## Entorno

Con **venv**:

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

Kernel de Jupyter: el del entorno activo (`ipykernel`). Abrir los cuadernos desde `notebooks/` (las rutas leen `../data/...`).

## Cómo ejecutar

1. `01_eda.ipynb` — exploración y **congela** `entrenamiento.csv` / `test.csv`.
2. `02_base.ipynb` — nulo + recta.
3. `03_ensambles.ipynb` — bosques, XGBoost, Shapley.
4. `04_svm.ipynb` — SVM RBF (arrastra lo anterior y compara).
5. `05_redes.ipynb` — redes, decisión de negocio y conclusión general.

Los hitos son acumulativos: cada cuaderno empieza con el contenido completo de los anteriores y añade su parte, con la numeración de secciones seguida (01: secciones 0–5; 02: 6–8; 03: 9–10; 04: 11; 05: 12–15). Cada uno se ejecuta solo, de principio a fin. Si solo queréis el cierre, basta con `05_redes`.

## Hitos del curso

| Semana | Entrega en este repo |
|---|---|
| 2 | `hitos/S02_viabilidad.md` |
| 5 | `notebooks/01_eda.ipynb` |
| 7 | `notebooks/02_base.ipynb` |
| 9 | `notebooks/03_ensambles.ipynb` |
| 11 | Tabla en `03`/`04`, `memoria/memoria_borrador.md`, `registro_ia/` |
| 14 | Repo completo + `memoria.pdf` + defensa oral |

## Demo web

Web en marcha: <https://stankevich1515-guardianes-del-bosque.hf.space/>

`demo/` contiene una web interactiva para la presentación: eliges el punto en un mapa, el tiempo del día, el peligro y el combustible, y devuelve las hectáreas previstas, la probabilidad de pasar de 1 ha y de 5 ha, la acción recomendada y qué variables empujan la predicción. Usa los mismos modelos finales del proyecto. Cómo arrancarla en local y subirla a Hugging Face Spaces: `demo/README.md`.

## Uso de IA

La IA está permitida, declarada y auditada. El resumen y las exportaciones van en `registro_ia/` (véase el README de esa carpeta). Formato de exportación: `fecha_integrante_herramienta`.
