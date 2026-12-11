# Ficha de viabilidad de los datos · Semana 2

**Asignatura:** Técnicas Avanzadas de Predicción en Negocios  
**Grupo:** Los Guardianes del Bosque  
**Fecha:** semana del 21–25 de septiembre de 2026

## Pregunta de negocio

Cuando se detecta un incendio forestal en la Comunitat Valenciana, ¿cuántas hectáreas acabará quemando?

La superficie final no se conoce al detectar el fuego. La predicción debe apoyarse solo en información disponible en ese momento (tiempo de estación, lugar, peligro, combustible).

## Datos

| | |
|---|---|
| **Fuente** | Estadística General de Incendios Forestales (EGIF) unida a observaciones diarias de AEMET |
| **Fichero de trabajo** | `egif_aemet_unido.csv` |
| **Unidad** | Un incendio (parte) |
| **Ámbito** | Alicante, Castellón y Valencia |
| **Periodo útil** | 2010–2023 (antes de 2010 la cobertura AEMET del mismo día es ~25 %; desde 2010 ~93 %) |
| **Respuesta** | `superficie_total_ha` (en el modelo: log(1 + ha)) |
| **Tamaño previsto** | ~4 600 incendios con provincia de la serie desde 2010 |

## Predictores admisibles (conocidos al detectar)

Temperatura, precipitación, humedad y viento de la estación AEMET más cercana ese día; distancia a la estación; días desde la última lluvia; provincia; comarca; coordenadas del punto de inicio; nivel de peligro; tipo(s) de combustible.

## Lo que no se usará (fuga)

Superficies desglosadas, municipios afectados, horas de llegada / control / extinción y, en general, cualquier dato que solo exista cuando el incendio ya ha crecido o se ha cerrado.

## Partición prevista

Corte temporal: entrenamiento 2010–2019, prueba 2020–2023. El test no se usa para elegir el modelo.

## Viabilidad

El problema es de **regresión**, con respuesta clara y tamaño suficiente para validación cruzada y un test temporal. Los datos son públicos / de uso autorizado para el trabajo académico. **Propuesta viable.**
