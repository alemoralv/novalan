# WoolAdvisor — Sistema de Recomendación de Compra de Lana Merina

> **Versión actual:** F11 (12 fases de construcción completadas, F0–F11)
> **Lenguaje:** Python 3.11+
> **Plataforma de desarrollo:** Windows (PowerShell)

---

## Tabla de contenido

1. [Resumen ejecutivo](#resumen-ejecutivo)
2. [Contexto del problema](#contexto-del-problema)
3. [Propósito del sistema](#propósito-del-sistema)
4. [Arquitectura general](#arquitectura-general)
5. [Fases de construcción (F0–F11)](#fases-de-construcción-f0f11)
   - [F0 — Ingesta de datos](#f0--ingesta-de-datos)
   - [F1–F3 — Features de mercado](#f1f3--features-de-mercado)
   - [F4–F5 — Features operativas](#f4f5--features-operativas)
   - [F6–F7 — Motor de reglas](#f6f7--motor-de-reglas)
   - [F8 — Asignación de volumen y reporte narrativo](#f8--asignación-de-volumen-y-reporte-narrativo)
   - [F9 — Backtest y calibración](#f9--backtest-y-calibración)
   - [F10 — Machine Learning supervisado y fine-tuning](#f10--machine-learning-supervisado-y-fine-tuning)
   - [F11 — Inferencia LLM fine-tuned con circuit breaker](#f11--inferencia-llm-fine-tuned-con-circuit-breaker)
6. [Estructura del repositorio](#estructura-del-repositorio)
7. [Requisitos e instalación](#requisitos-e-instalación)
8. [Guía de uso](#guía-de-uso)
9. [Archivos de configuración](#archivos-de-configuración)
10. [Suite de pruebas](#suite-de-pruebas)
11. [Solución de problemas](#solución-de-problemas)
12. [Glosario](#glosario)

---

## Resumen ejecutivo

WoolAdvisor es un sistema de software que ayuda al área de compras de una empresa textil mexicana a decidir **cuándo y cuánto comprar de lana merina australiana**, organizado por **micronaje** (grosor de la fibra). El sistema analiza precios de mercado, tipo de cambio AUD/USD, inventario actual, contratos pendientes y premios de proveedores, y emite una de tres señales para cada micronaje:

| Señal         | Significado                                          |
| -------------- | ---------------------------------------------------- |
| **BUY**  | Condiciones favorables — se recomienda comprar      |
| **HOLD** | Condiciones neutrales — mantener posición actual   |
| **WAIT** | Condiciones desfavorables — esperar mejores precios |

Además de la señal, el sistema entrega:

- **Kilos recomendados** por micronaje (en lotes de 22,000 kg).
- **Costo estimado en USD** de la compra sugerida.
- **Nivel de confianza** (30–95 %) que indica qué tan fuerte es la señal.
- **Reporte narrativo en español** con resumen ejecutivo y contexto de mercado, listo para compartirse con dirección.

El sistema es **reproducible** (mismos datos → mismos resultados), **explicable** (cada señal muestra los factores que la generaron) y **modular** (cada fase se puede ejecutar, probar y auditar de forma independiente).

---

## Contexto del problema

La compra de lana merina es una decisión compleja que depende de múltiples factores:

- **Precio por micronaje:** La lana se clasifica por grosor de fibra (medido en micras). Micronajes finos (17–19 µ) son más caros y volátiles que los gruesos (21–23 µ). Los precios fluctúan semanalmente en los mercados internacionales.
- **Tipo de cambio AUD/USD:** La lana se cotiza en dólares australianos, pero la empresa opera en dólares americanos. Movimientos del tipo de cambio afectan directamente el costo real.
- **Tiempos de entrega:** Desde la confirmación de compra hasta la recepción del material pueden pasar de 8 a 16 semanas, lo que obliga a planificar con anticipación.
- **Cobertura de inventario:** La empresa necesita mantener suficiente lana para operar sin interrupciones (meta: 10 semanas de cobertura).
- **Concentración de proveedores:** Depender de pocos proveedores implica riesgo. El sistema monitorea esta concentración.

Antes de WoolAdvisor, estas decisiones se tomaban con base en experiencia y revisión manual de precios. El sistema formaliza y automatiza este análisis.

---

## Propósito del sistema

1. **Reducir el costo promedio de compra** al identificar momentos oportunos para adquirir lana.
2. **Garantizar continuidad operativa** al alertar cuando la cobertura de inventario es insuficiente.
3. **Estandarizar el proceso de decisión** con reglas explícitas, auditables y calibrables.
4. **Generar reportes automatizados** en español, listos para presentar a dirección.
5. **Permitir evolución progresiva** del sistema: desde reglas manuales hasta modelos de machine learning e inteligencia artificial.

---

## Arquitectura general

El sistema sigue un pipeline secuencial de 9 pasos orquestado por un archivo central (`weekly_run.py`):

```mermaid
flowchart TD
    A["📊 Archivos Excel\n(data/raw/)"] --> B["F0: Ingesta\nbuild_master.py"]
    B --> C["master_weekly_usd.csv\nops_purchases.csv\npending_contracts.csv"]
    C --> D["F1–F3: Features de mercado\nbuild_market_features.py"]
    C --> E["F4–F5: Features operativas\nbuild_ops_features.py"]
    D --> F["F6–F7: Motor de señales\nrules_engine.py | ml_engine.py | llmft_engine.py"]
    E --> F
    F --> G["signals.csv"]
    G --> H["F8: Asignación\nallocator.py"]
    H --> I["F8: Narrador\nnarrator.py"]
    I --> J["📝 report_YYYY-MM-DD_HHMMSS.json"]
    G --> K["F9: Backtest + Calibración\n(opcional)"]
```

**Orquestador semanal:**

```
python -m src.run.weekly_run
```

Este comando ejecuta todo el pipeline en orden. Cada paso registra su estado (OK / ERROR / SKIPPED) con duración en segundos, tanto en consola como en archivo de log.

---

## Fases de construcción (F0–F11)

El sistema se construyó en 12 fases incrementales. Cada fase agrega funcionalidad nueva sin romper lo existente.

---

### F0 — Ingesta de datos

**Módulo:** `src/ingest/build_master.py`

**Qué hace en lenguaje sencillo:**
Lee los archivos Excel con datos reales de la empresa y los transforma en tablas limpias y estandarizadas que el resto del sistema puede procesar.

**Archivos de entrada (Excel):**

| Archivo                            | Hoja(s)                   | Contenido                                                                                           |
| ---------------------------------- | ------------------------- | --------------------------------------------------------------------------------------------------- |
| `Analisis_precio_de_Lana.xlsx`   | BaseDatos, Tabla(Precios) | Precios semanales por micronaje en AUD y USD, tipo de cambio AUD/USD, indicador EMI                 |
| `Analisis_Indicadores.xlsx`      | Indicadores               | Respaldo de tipo de cambio e indicadores de mercado                                                 |
| `CONTROL_DE_CONFIRMACIONES.xlsx` | LPeinado, Fuhrmann        | Historial de compras reales (contratos, proveedores, precios, kilos, fechas) y contratos pendientes |

**Archivos de salida (CSV):**

| Archivo                   | Contenido                                                                                            |
| ------------------------- | ---------------------------------------------------------------------------------------------------- |
| `master_weekly_usd.csv` | Serie semanal de precios USD por micronaje (17–23 µ), tipo de cambio, EMI y cambios porcentuales   |
| `ops_purchases.csv`     | Historial de compras: fecha, proveedor, micronaje, precio USD/kg, kilos, tiempos de entrega, estatus |
| `pending_contracts.csv` | Contratos confirmados que aún no han llegado: kilos, fecha estimada de embarque                     |

**Detalles técnicos:**

- Los nombres de columnas en los Excels varían (acentos, saltos de línea, espacios); el sistema usa normalización fuzzy para encontrarlos.
- Los micronajes de NOVALAN (18.5, 19.5, 20.5, etc.) se mapean al bucket de mercado más cercano (18, 19, 20, etc.) usando la tabla `micron_bucket_map` en la configuración.
- Se genera un reporte de calidad (QA Report) automático que muestra NaN por columna, huecos en la serie temporal, y estadísticas de precios.

**Comando independiente:**

```powershell
python -m src.ingest.build_master
```

---

### F1–F3 — Features de mercado

**Módulo:** `src/features/build_market_features.py`

**Qué hace en lenguaje sencillo:**
Calcula indicadores técnicos sobre los precios de cada micronaje para detectar tendencias, volatilidad, y si el precio actual es caro o barato en contexto histórico.

**Features generadas por micronaje (17–23 µ):**

| Feature                 | Descripción accesible                                                                                             |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------ |
| `ema_4w`, `ema_12w` | Promedios móviles exponenciales de 4 y 12 semanas — miden la tendencia a corto y mediano plazo                   |
| `ema_cross`           | Cruce de promedios — cuando el corto cruza por debajo del largo, la tendencia es bajista (favorable para comprar) |
| `slope_4w`            | Pendiente del precio en las últimas 4 semanas — indica si el precio está subiendo o bajando                     |
| `accel_4w`            | Aceleración — si la velocidad de cambio está aumentando o disminuyendo                                          |
| `vol_8w`              | Volatilidad de 8 semanas — qué tan bruscos son los movimientos de precio                                         |
| `range_8w`            | Rango de precio en 8 semanas — diferencia entre máximo y mínimo relativa al promedio                            |
| `shock_flag`          | Bandera de shock — se activa cuando hay un movimiento mayor a 2 desviaciones estándar                            |
| `pctl_156w`           | Percentil histórico de 3 años — indica si el precio actual está barato (< 30) o caro (> 70)                    |
| `zscore_52w`          | Z-score de 1 año — cuántas desviaciones estándar separan el precio actual de la media anual                    |

**Features globales (no dependen de micronaje):**

| Feature                | Descripción                                                         |
| ---------------------- | -------------------------------------------------------------------- |
| `spread_fine_coarse` | Ratio de precio entre lana fina (18 µ) y gruesa (22 µ)             |
| `spread_slope_8w`    | Tendencia del spread fino/grueso en 8 semanas                        |
| `audusd_momentum`    | Impulso del tipo de cambio AUD/USD respecto a su media de 12 semanas |
| `audusd_vol_8w`      | Volatilidad del tipo de cambio en 8 semanas                          |

**Principio fundamental:** Todas las features se calculan **sin leakage temporal** — en la semana *t*, solo se usan datos hasta la semana *t*, nunca datos futuros.

**Archivo de salida:** `data/processed/market_features.csv`

**Comando independiente:**

```powershell
python -m src.features.build_market_features
```

---

### F4–F5 — Features operativas

**Módulo:** `src/features/build_ops_features.py`

**Qué hace en lenguaje sencillo:**
Analiza el historial de compras reales de la empresa para entender patrones de consumo, urgencia de reabastecimiento y comportamiento de proveedores.

**Features generadas por micronaje:**

| Feature                                | Descripción                                                                               |
| -------------------------------------- | ------------------------------------------------------------------------------------------ |
| `weekly_kg_{mic}`                    | Kilos comprados en esa semana para el micronaje                                            |
| `weekly_purchases_{mic}`             | Número de contratos registrados esa semana                                                |
| `weekly_avg_premium_{mic}`           | Premio (o descuento) promedio pagado vs. precio de mercado, en puntos base (1 bp = 0.01 %) |
| `rolling_monthly_consumption_{mic}`  | Consumo mensual estimado con ventana de 12 meses                                           |
| `months_since_last_purchase_{mic}`   | Meses transcurridos desde la última compra de ese micronaje                               |
| `purchase_frequency_quarterly_{mic}` | Número de compras en el último trimestre                                                 |

**Features globales:**

| Feature                 | Descripción                                                                            |
| ----------------------- | --------------------------------------------------------------------------------------- |
| `avg_lead_time_days`  | Tiempo promedio de entrega en días (últimas 20 compras)                               |
| `lead_time_trend`     | Cambio del lead time respecto a hace 1 año                                             |
| `herfindahl_supplier` | Índice de concentración de proveedores (0 = muy diversificado, 1 = un solo proveedor) |

**Análisis de premios:** Se genera un archivo adicional `purchase_analysis.csv` que cruza cada compra real con el precio de mercado vigente para calcular el premio/descuento pagado, con winsorización a ±1,500 bps para evitar outliers.

**Archivos de salida:**

- `data/processed/ops_features.csv`
- `data/processed/purchase_analysis.csv`

**Comando independiente:**

```powershell
python -m src.features.build_ops_features
```

---

### F6–F7 — Motor de reglas

**Módulo:** `src/signal/rules_engine.py`

**Qué hace en lenguaje sencillo:**
Combina todas las features de mercado y operativas en un puntaje compuesto (0.0 a 1.0) por cada micronaje y semana, y emite la señal BUY, HOLD o WAIT según umbrales definidos.

**Componentes del puntaje y sus pesos:**

| Componente                                               | Peso | Qué evalúa                                                          |
| -------------------------------------------------------- | ---- | --------------------------------------------------------------------- |
| **Tendencia** (`trend`)                          | 20 % | Dirección del precio: ¿está bajando (favorable) o subiendo?        |
| **Volatilidad** (`volatility`)                   | 10 % | Estabilidad del mercado: ¿hay shocks o calma?                        |
| **Valor relativo** (`relative_value`)            | 25 % | ¿El precio está barato o caro vs. los últimos 3 años?             |
| **Spread de calidad** (`quality_spread`)         | 10 % | ¿Los finos se están abaratando respecto a los gruesos, o viceversa? |
| **Tipo de cambio** (`fx`)                        | 15 % | ¿El AUD se está debilitando (mejora poder de compra en USD)?        |
| **Urgencia de inventario** (`inventory_urgency`) | 15 % | ¿Hace cuánto no se compra? ¿Hay suficiente cobertura?              |
| **Premio de proveedor** (`supplier_premium`)     | 5 %  | ¿Se está consiguiendo buen precio vs. mercado?                      |

**Umbrales de decisión:**

| Condición             | Señal         |
| ---------------------- | -------------- |
| Puntaje ≥ 0.60        | **BUY**  |
| 0.30 ≤ Puntaje < 0.60 | **HOLD** |
| Puntaje < 0.30         | **WAIT** |

**Nivel de confianza:**
Se calcula como un valor entre 30 % y 95 %, considerando:

- Distancia del puntaje a los umbrales (más lejos = más confianza).
- Consenso entre componentes (todos apuntan al mismo lado = +10 %).
- Conflicto entre componentes (máxima dispersión > 0.6 = −15 %).

**Factores clave:** Para cada señal, el sistema reporta los 2 componentes más influyentes con su razonamiento en texto.

**Archivo de salida:** `data/processed/signals.csv`

**Comando independiente:**

```powershell
python -m src.signal.rules_engine
```

---

### F8 — Asignación de volumen y reporte narrativo

Esta fase tiene dos módulos que trabajan en conjunto.

#### Asignación (`src/signal/allocator.py`)

**Qué hace en lenguaje sencillo:**
Convierte las señales (BUY/HOLD/WAIT) en una recomendación concreta de **cuántos kilos comprar** de cada micronaje.

**Lógica de asignación:**

1. **Estimar cobertura actual:** Calcula semanas de inventario restante por micronaje basándose en consumo mensual y tiempo desde la última compra.
2. **Sumar pendientes:** Agrega kilos de contratos pendientes que aún no llegan.
3. **Calcular brecha:** Diferencia entre la meta de cobertura (10 semanas) y la cobertura actual + pendientes.
4. **Priorizar:** `prioridad = (60 % × urgencia) + (40 % × puntaje de valor)`.
5. **Asignar lotes:** Solo para micronajes con señal BUY y brecha > 0 se asignan lotes de 22,000 kg. Si la urgencia es > 70 % pero el cálculo da 0 kg, se fuerza al menos 1 lote.

**Niveles de urgencia:**

| Cobertura actual | Nivel    |
| ---------------- | -------- |
| < 4 semanas      | CRITICAL |
| 4–8 semanas     | HIGH     |
| 8–12 semanas    | MODERATE |
| > 12 semanas     | LOW      |

#### Narrador (`src/report/narrator.py`)

**Qué hace en lenguaje sencillo:**
Toma los datos numéricos del allocator y genera un reporte en español con resumen ejecutivo, contexto de mercado y razonamiento por micronaje.

**Backends de generación (en orden de prioridad):**

1. **Anthropic Claude** — si hay `ANTHROPIC_API_KEY` configurada.
2. **OpenAI** — si hay `OPENAI_API_KEY` configurada.
3. **Ollama local** — si hay un modelo corriendo en `localhost:11434`.
4. **Fallback por plantillas** — siempre funciona, no requiere nada externo.

**Validaciones de seguridad:**

- El LLM **no puede alterar** las señales, el porcentaje de confianza ni los kilos recomendados.
- Si el LLM modifica algún campo numérico, se descarta su respuesta y se usa el fallback.
- El output se valida contra un JSON Schema estricto.

**Archivo de salida:** `data/output/report_YYYY-MM-DD_HHMMSS.json`

El reporte JSON contiene (campos principales):

```json
{
  "report_date": "2026-02-20",
  "generated_at": "2026-02-20T15:30:00+00:00",
  "model_used": "gpt-5.2-pro-2025-12-11",
  "executive_summary_es": "Texto resumen...",
  "market_context_es": "Contexto de mercado...",
  "data_coverage_es": "Cobertura de datos usada...",
  "signal_diagnostics_es": "Diagnóstico de señales...",
  "risk_watchouts_es": "Riesgos y alertas...",
  "recommended_actions_es": ["Acción 1", "Acción 2"],
  "analysis_context": {},
  "signals": [
    {
      "micron": 18,
      "signal": "BUY",
      "confidence_pct": 72,
      "reasoning_es": "Explicación en español...",
      "key_factors": ["factor 1", "factor 2"],
      "recommended_kg": 22000,
      "urgency": "HIGH",
      "estimated_cost_usd": 237600.00
    }
  ],
  "total_recommended_kg": 66000,
  "total_estimated_cost_usd": 712800.00
}
```

---

### F9 — Backtest y calibración

#### Backtest (`src/eval/backtest.py`)

**Qué hace en lenguaje sencillo:**
Simula qué habría pasado si se hubieran seguido las recomendaciones de WoolAdvisor en el pasado, y compara los resultados contra dos estrategias alternativas.

**Estrategias comparadas:**

| Estrategia         | Lógica                                                                        |
| ------------------ | ------------------------------------------------------------------------------ |
| `wooladvisor`    | Compra un lote de 22,000 kg cada vez que hay señal BUY                        |
| `naive_monthly`  | Compra un lote de cada micronaje la primera semana de cada mes (sin análisis) |
| `actual_novalan` | Compras reales que hizo la empresa en el periodo de prueba                     |

**Métricas clave:**

- **Costo promedio USD/kg** por estrategia y por micronaje.
- **Ahorro (%) vs. naive y vs. actual** — indica cuánto mejor (o peor) es WoolAdvisor.
- **Estabilidad de señales** — proporción de cambios de señal semana a semana (menor = más estable).
- **Precisión de BUY** — de las señales BUY, en cuántas el precio subió en las siguientes 4 semanas (confirmando que era buen momento para comprar).

**Parámetros del backtest (configurables en `backtest.yaml`):**

- Periodo de prueba: últimas 52 semanas.
- Tamaño de lote: 22,000 kg.
- Lead time de referencia: 12 semanas.

**Archivos de salida:**

- `data/output/backtest_results.json` — resultados resumidos.
- `data/output/backtest_detail.csv` — detalle de cada compra simulada.

**Comando independiente:**

```powershell
python -m src.eval.backtest
```

#### Calibración (`src/eval/calibrate.py`)

**Qué hace en lenguaje sencillo:**
Prueba cientos de combinaciones de pesos y umbrales para encontrar la configuración que minimiza el costo promedio de compra.

**Tipos de exploración:**

1. **Muestreo aleatorio** (200+ configuraciones) — genera pesos aleatorios para cada componente.
2. **Análisis de sensibilidad** — varía un componente a la vez (×0.5, ×0.75, ×1.0, ×1.25, ×1.5) para medir su impacto.
3. **Grid de umbrales** — combina distintos valores de `buy_score` (0.45–0.70) y `wait_score` (0.20–0.40).

Al terminar, imprime las 5 mejores configuraciones y los componentes más influyentes.

**Archivos de salida:**

- `data/output/calibration_results.csv`
- `data/output/sensitivity_analysis.csv`

**Comando independiente:**

```powershell
python -m src.eval.calibrate --n-samples 200
```

---

### F10 — Machine Learning supervisado y fine-tuning

**Módulos:**

- `src/ml/build_training_dataset.py` — construcción del dataset de entrenamiento.
- `src/ml/train_signal_model.py` — entrenamiento del modelo tabular.
- `src/signal/ml_engine.py` — inferencia en el pipeline.
- `colab/F10_unsloth_colab.py` — fine-tuning de LLM en Google Colab.

**Qué hace en lenguaje sencillo:**
Entrena un modelo de machine learning que aprende a replicar las decisiones del motor de reglas, para eventualmente mejorarlo o reemplazarlo. Es un enfoque "maestro-alumno": el motor de reglas (F6–F7) es el maestro que genera las etiquetas, y el modelo ML es el alumno que aprende a imitarlo.

#### Dataset de entrenamiento

Para cada combinación (semana, micronaje) se extraen features de mercado y operativas específicas para ese micronaje, evitando leakage cruzado entre micronajes. La etiqueta objetivo es la señal del motor de reglas (BUY=2, HOLD=1, WAIT=0).

Adicionalmente, se generan datasets en formato **SFT (Supervised Fine-Tuning)** como JSONL, listos para entrenar modelos de lenguaje con frameworks como Unsloth:

- `data/output/sft_signal_train.jsonl` (80 % para entrenamiento)
- `data/output/sft_signal_valid.jsonl` (20 % para validación)

#### Modelo tabular

- **Algoritmo:** RandomForestClassifier (scikit-learn).
- **Hiperparámetros:** 500 árboles, profundidad máxima 10, mínimo 3 muestras por hoja, pesos balanceados.
- **Split temporal:** Las últimas 12 semanas se reservan para prueba (no se usa validación cruzada estándar para respetar la secuencia temporal).
- **Métricas:** Accuracy, Macro F1, reporte de clasificación por clase, top 25 features más importantes.

**Artefactos generados:**

- `data/output/ml/signal_model.joblib` — modelo serializado.
- `data/output/ml/signal_model_metrics.json` — métricas de evaluación.

#### Fine-tuning en Colab

El script `colab/F10_unsloth_colab.py` permite entrenar un modelo de lenguaje (ej. Llama-3.1-8B) con LoRA usando Unsloth en GPU de Google Colab, a partir de los datasets SFT generados localmente.

**Comandos:**

```powershell
# Entrenar modelo tabular y generar datasets SFT
python -m src.run.weekly_run --train-ml --dry-run

# Entrenar modelo tabular directamente
python -m src.ml.build_training_dataset
python -m src.ml.train_signal_model

# Ejecutar pipeline con backend ML
python -m src.run.weekly_run --decision-backend ml
```

---

### F11 — Inferencia LLM fine-tuned con circuit breaker

**Módulos:**

- `src/signal/llmft_engine.py` — motor de señales con fallback robusto.
- `src/ml/llmft_inference.py` — adaptador de comunicación con proveedores LLM.

**Qué hace en lenguaje sencillo:**
Permite usar un modelo de lenguaje fine-tuned (entrenado en F10) como motor de decisión, con protecciones automáticas para que el pipeline nunca se detenga si el modelo falla.

#### Cadena de fallback

Cuando se usa `--decision-backend llmft`, el sistema intenta generar cada señal así:

```
1. LLM fine-tuned (Ollama o API compatible con OpenAI)
       ↓ (si falla)
2. Modelo ML tabular (F10, si existe signal_model.joblib)
       ↓ (si falla)
3. Motor de reglas (F6–F7, siempre disponible)
```

Nunca se detiene el pipeline por un error del proveedor LLM.

#### Circuit breaker

Es un mecanismo de protección inspirado en ingeniería de sistemas distribuidos:

- Si el proveedor LLM falla **N veces consecutivas** (por defecto 3), el circuit breaker **se abre**.
- Con el breaker abierto, el sistema **no intenta llamar al LLM** y va directo al fallback. Esto evita acumular timeouts y latencia innecesaria.
- El breaker se **cierra automáticamente** después de un periodo de enfriamiento (por defecto 60 segundos).
- Al iniciar una nueva corrida, el breaker siempre empieza cerrado.

#### Proveedores soportados

| Proveedor                           | Configuración                                                       |
| ----------------------------------- | -------------------------------------------------------------------- |
| **Ollama** (local)            | `WOOL_LLMFT_PROVIDER=ollama` + `WOOL_LLMFT_MODEL=wooladvisor-ft` |
| **API compatible con OpenAI** | `WOOL_LLMFT_PROVIDER=openai_compatible` + URL + API key            |

#### Variables de entorno

```powershell
$env:WOOL_LLMFT_PROVIDER = "ollama"
$env:WOOL_LLMFT_MODEL = "wooladvisor-ft"
$env:WOOL_LLMFT_BASE_URL = "http://127.0.0.1:11434"
$env:WOOL_LLMFT_API_KEY = ""
$env:WOOL_LLMFT_TIMEOUT_SEC = "8"
$env:WOOL_LLMFT_CB_ENABLED = "true"
$env:WOOL_LLMFT_CB_FAIL_THRESHOLD = "3"
$env:WOOL_LLMFT_CB_COOLDOWN_SEC = "60"
```

#### Evaluación F11

Cuando se ejecuta con `--backtest`, se genera `data/output/ml/llmft_eval.json` con:

| Métrica                     | Significado                                                    |
| ---------------------------- | -------------------------------------------------------------- |
| `agreement_vs_rules`       | % de señales iguales al motor de reglas                       |
| `agreement_vs_ml`          | % de señales iguales al modelo tabular                        |
| `signal_distribution_pct`  | Distribución de BUY/HOLD/WAIT generadas                       |
| `coverage_no_fallback_pct` | % de señales generadas directamente por el LLM (sin fallback) |
| `avg_latency_ms`           | Latencia promedio por predicción en milisegundos              |

**Comandos:**

```powershell
# Pipeline con backend fine-tuned
python -m src.run.weekly_run --decision-backend llmft --dry-run

# Con backtest y métricas F11
python -m src.run.weekly_run --decision-backend llmft --backtest

# Circuit breaker agresivo (para endpoints inestables)
$env:WOOL_LLMFT_CB_FAIL_THRESHOLD = "2"
$env:WOOL_LLMFT_CB_COOLDOWN_SEC = "120"
python -m src.run.weekly_run --decision-backend llmft --dry-run
```

---

## Estructura del repositorio

```text
Novalan/
├── config/
│   ├── project.yaml          # Rutas, archivos fuente, micronajes, frecuencia
│   ├── rules.yaml            # Pesos de componentes y umbrales de decisión
│   └── backtest.yaml         # Parámetros de simulación económica
│
├── data/
│   ├── raw/                  # Archivos Excel fuente (no se versionan)
│   ├── processed/            # CSVs intermedios generados por el pipeline
│   │   ├── master_weekly_usd.csv
│   │   ├── ops_purchases.csv
│   │   ├── pending_contracts.csv
│   │   ├── market_features.csv
│   │   ├── ops_features.csv
│   │   ├── purchase_analysis.csv
│   │   ├── signals.csv
│   │   └── ml_training_signals.csv
│   └── output/               # Reportes y artefactos finales
│       ├── report_YYYY-MM-DD_HHMMSS.json
│       ├── backtest_results.json
│       ├── backtest_detail.csv
│       ├── calibration_results.csv
│       ├── sensitivity_analysis.csv
│       ├── sft_signal_train.jsonl
│       ├── sft_signal_valid.jsonl
│       └── ml/
│           ├── signal_model.joblib
│           ├── signal_model_metrics.json
│           └── llmft_eval.json
│
├── src/
│   ├── __init__.py
│   ├── ingest/
│   │   ├── __init__.py
│   │   └── build_master.py         # F0: Lectura y limpieza de Excels
│   ├── features/
│   │   ├── __init__.py
│   │   ├── build_market_features.py  # F1–F3: Features técnicas de mercado
│   │   └── build_ops_features.py     # F4–F5: Features operativas
│   ├── signal/
│   │   ├── __init__.py
│   │   ├── rules_engine.py           # F6–F7: Motor de reglas
│   │   ├── ml_engine.py              # F10: Motor ML tabular
│   │   ├── llmft_engine.py           # F11: Motor LLM fine-tuned
│   │   └── allocator.py              # F8: Asignación de volumen
│   ├── ml/
│   │   ├── __init__.py
│   │   ├── build_training_dataset.py  # F10: Construcción de dataset
│   │   ├── train_signal_model.py      # F10: Entrenamiento de modelo
│   │   └── llmft_inference.py         # F11: Adaptador de inferencia remota
│   ├── eval/
│   │   ├── __init__.py
│   │   ├── backtest.py               # F9: Simulación económica
│   │   └── calibrate.py              # F9: Búsqueda de parámetros óptimos
│   ├── report/
│   │   ├── __init__.py
│   │   └── narrator.py               # F8: Generación de reporte narrativo
│   └── run/
│       ├── __init__.py
│       └── weekly_run.py             # Orquestador semanal (punto de entrada)
│
├── tests/
│   ├── __init__.py
│   ├── test_build_master.py          # Pruebas de ingesta
│   ├── test_market_features.py       # Pruebas de features de mercado
│   ├── test_ops_features.py          # Pruebas de features operativas
│   ├── test_rules_engine.py          # Pruebas del motor de reglas
│   ├── test_allocator.py             # Pruebas de asignación
│   ├── test_backtest.py              # Pruebas de backtest
│   ├── test_narrator.py              # Pruebas del narrador
│   ├── test_weekly_run.py            # Pruebas end-to-end del pipeline
│   ├── test_f10_ml.py               # Pruebas de ML
│   └── test_f11_llmft.py            # Pruebas de LLM fine-tuned
│
├── colab/
│   ├── F10_unsloth_colab.py          # Script de fine-tuning LoRA en Colab
│   └── README_F10_COLAB.md           # Guía para ejecutar en Colab
│
├── logs/                             # Logs de ejecución (un archivo por corrida)
├── .gitignore
├── requirements.txt
└── README.md                         # Este documento
```

---

## Requisitos e instalación

### Requisitos del sistema

- **Python** 3.11 o superior (probado en 3.12).
- **PowerShell** en Windows.
- **Archivos Excel** fuente en `data/raw/` con los nombres definidos en `config/project.yaml`.

### Instalación

Desde la carpeta del proyecto:

```powershell
cd C:\Users\alexm\projects\Novalan
```

**Opción A — Instalación directa:**

```powershell
pip install -r requirements.txt
```

**Opción B — Con entorno virtual (recomendado):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Dependencias principales

| Paquete                     | Uso                                               |
| --------------------------- | ------------------------------------------------- |
| `pandas`                  | Manipulación de datos tabulares                  |
| `openpyxl`                | Lectura de archivos Excel                         |
| `pyyaml`                  | Lectura de archivos de configuración             |
| `numpy`                   | Cálculos numéricos                              |
| `scikit-learn`            | Entrenamiento de modelo ML (F10)                  |
| `jsonschema`              | Validación de reportes JSON                      |
| `matplotlib`, `seaborn` | Visualización (disponible para análisis ad-hoc) |
| `yfinance`                | Datos financieros (disponible para extensiones)   |
| `scipy`                   | Funciones estadísticas                           |

### Dependencias opcionales (para narrador LLM)

```powershell
pip install anthropic     # Para usar Anthropic Claude como narrador
pip install openai        # Para usar OpenAI como narrador
```

Para Ollama, instalar el software desde [ollama.com](https://ollama.com) y correr:

```powershell
ollama serve
```

> Si no se instala ningún LLM, el narrador usa plantillas (funciona igual, sin narrativa personalizada).

---

## Guía de uso

### Ejecución estándar (pipeline completo)

```powershell
# Última semana disponible en los datos
python -m src.run.weekly_run

# Fecha específica
python -m src.run.weekly_run --date 2026-02-13

# Modo de prueba (no guarda archivos)
python -m src.run.weekly_run --dry-run

# Con backtest económico
python -m src.run.weekly_run --backtest
```

### Backends de decisión

```powershell
# Motor de reglas (default)
python -m src.run.weekly_run --decision-backend rules

# Modelo ML tabular (requiere entrenamiento previo)
python -m src.run.weekly_run --decision-backend ml

# LLM fine-tuned (requiere proveedor configurado)
python -m src.run.weekly_run --decision-backend llmft
```

### Entrenamiento ML

```powershell
# Entrenar y luego correr pipeline
python -m src.run.weekly_run --train-ml --dry-run

# Solo entrenar (sin pipeline)
python -m src.ml.build_training_dataset
python -m src.ml.train_signal_model
```

### Ejecución módulo por módulo (para depuración)

```powershell
python -m src.ingest.build_master
python -m src.features.build_market_features
python -m src.features.build_ops_features
python -m src.signal.rules_engine
python -m src.eval.backtest
python -m src.eval.calibrate --n-samples 50
```

### Qué hace exactamente `weekly_run`

| Paso | Nombre               | Qué hace                                                     |
| ---- | -------------------- | ------------------------------------------------------------- |
| 1    | Leer configuraciones | Carga `project.yaml`, `rules.yaml`, `backtest.yaml`     |
| 2    | Ingesta              | Lee Excels y genera CSVs maestros                             |
| 3    | Features de mercado  | Calcula indicadores técnicos                                 |
| 4    | Features operativas  | Calcula indicadores de inventario y proveedores               |
| 4.5  | Entrenamiento ML     | *(solo con `--train-ml`)* Genera dataset y entrena modelo |
| 5    | Motor de señales    | Genera BUY/HOLD/WAIT por micronaje y semana                   |
| 6    | Allocator            | Convierte señales en kilos recomendados                      |
| 7    | Narrador             | Genera reporte narrativo en español                          |
| 7.5  | Backtest             | *(solo con `--backtest`)* Simula estrategias              |
| 7.6  | Evaluación F11      | *(solo con `--backtest` y `--decision-backend llmft`)*  |
| 8    | Guardar outputs      | Persiste reporte JSON*(omitido en `--dry-run`)*           |
| 9    | Resumen en consola   | Imprime tabla resumen con señales y recomendaciones          |

Cada paso registra: `[YYYY-MM-DD HH:MM:SS] PASO N: nombre — STATUS — duración Xs`

### Verificar resultados

```powershell
# Archivos generados
Get-ChildItem .\data\processed\
Get-ChildItem .\data\output\
Get-ChildItem .\logs\

# Último reporte
$report = Get-ChildItem .\data\output\report_*.json |
  Sort-Object LastWriteTime -Descending |
  Select-Object -First 1
Get-Content $report.FullName
```

### Variables de entorno para LLM

```powershell
# Narrador (F8)
$env:ANTHROPIC_API_KEY = "sk-ant-..."
$env:OPENAI_API_KEY = "sk-..."

# Motor fine-tuned (F11)
$env:WOOL_LLMFT_PROVIDER = "ollama"
$env:WOOL_LLMFT_MODEL = "wooladvisor-ft"
$env:WOOL_LLMFT_BASE_URL = "http://127.0.0.1:11434"
$env:WOOL_LLMFT_TIMEOUT_SEC = "8"
```

---

## Archivos de configuración

### `config/project.yaml`

Define la estructura de datos del proyecto.

```yaml
paths:
  raw_dir: "data/raw"
  processed_dir: "data/processed"
  output_dir: "data/output"
  logs_dir: "logs"

market:
  source_files:
    base_datos: "Analisis_precio_de_Lana.xlsx"
    indicadores: "Analisis_Indicadores.xlsx"
    confirmaciones: "CONTROL_DE_CONFIRMACIONES.xlsx"
  target_microns: [17, 18, 19, 20, 21, 22, 23]
  novalan_microns: [18.5, 19.5, 20.5, 21.0, 21.5, 22.5, 23.5]
  micron_bucket_map:
    18.5: 18
    19.5: 19
    20.5: 20
    21.0: 21
    21.5: 21
    22.5: 22
    23.5: 23

frequency: "W-THU"
currency: "USD"
```

### `config/rules.yaml`

Define los pesos y umbrales del motor de reglas.

```yaml
weights:
  trend: 0.20
  volatility: 0.10
  relative_value: 0.25
  quality_spread: 0.10
  fx: 0.15
  inventory_urgency: 0.15
  supplier_premium: 0.05

thresholds:
  buy_score: 0.60
  wait_score: 0.30

coverage_target_weeks: 10
```

### `config/backtest.yaml`

Define parámetros de simulación económica.

```yaml
holdout_weeks: 52
walk_forward_step: 4
min_train_weeks: 80
baselines:
  - naive_monthly
  - actual_novalan
lot_size_kg: 22000
lead_time_weeks: 12
```

---

## Suite de pruebas

Todas las pruebas usan `pytest` y se encuentran en la carpeta `tests/`.

```powershell
# Suite completa
pytest -q

# Prueba específica
pytest tests/test_rules_engine.py -q
pytest tests/test_weekly_run.py -q
pytest tests/test_f10_ml.py -q
pytest tests/test_f11_llmft.py -q
```

| Archivo de prueba           | Qué valida                                              |
| --------------------------- | -------------------------------------------------------- |
| `test_build_master.py`    | Lectura de Excels, normalización, mapeo de micronajes   |
| `test_market_features.py` | Cálculo de EMAs, volatilidad, percentiles, sin leakage  |
| `test_ops_features.py`    | Features operativas, premios, consumo rolling            |
| `test_rules_engine.py`    | Puntajes por componente, umbrales, señales              |
| `test_allocator.py`       | Lógica de cobertura, urgencia, asignación de lotes     |
| `test_backtest.py`        | Simulación de estrategias, cálculo de métricas        |
| `test_narrator.py`        | Generación de reportes, validación de schema, fallback |
| `test_weekly_run.py`      | Pipeline end-to-end, flags CLI, manejo de errores        |
| `test_f10_ml.py`          | Dataset ML, entrenamiento, inferencia, formato de salida |
| `test_f11_llmft.py`       | Engine LLMFT, circuit breaker, cadena de fallback        |

---

## Solución de problemas

| Problema                                 | Causa probable                                | Solución                                                                    |
| ---------------------------------------- | --------------------------------------------- | ---------------------------------------------------------------------------- |
| `FileNotFoundError` en ingesta         | Nombres o ruta de Excels incorrectos          | Revisar `data/raw/` y `config/project.yaml` → `source_files`          |
| `ModuleNotFoundError: anthropic`       | Paquete no instalado                          | `pip install anthropic` o dejar sin API key (usa fallback)                 |
| `ModuleNotFoundError: openai`          | Paquete no instalado                          | `pip install openai` o dejar sin API key                                   |
| Narrador tarda mucho con Ollama          | Modelo no descargado o Ollama no corriendo    | Verificar `ollama serve` y `ollama list`                                 |
| `--dry-run` genera archivos            | Bug (no debería pasar)                       | Reportar;`--dry-run` omite escritura a `logs/` y `data/output/`        |
| Señales todas iguales (ej. todo HOLD)   | Datos insuficientes o umbrales muy estrictos  | Revisar rango de fechas en `master_weekly_usd.csv`; ajustar `rules.yaml` |
| Backtest sin datos de `actual_novalan` | No hay compras reales en el periodo de prueba | Revisar `ops_purchases.csv` y rango de `holdout_weeks`                   |
| Modelo ML no existe para backend `ml`  | No se ha entrenado                            | Correr `python -m src.run.weekly_run --train-ml` primero                   |
| Timeout en backend `llmft`             | Endpoint lento o caído                       | Subir `WOOL_LLMFT_TIMEOUT_SEC`; verificar endpoint                         |
| JSON inválido del proveedor LLMFT       | Modelo genera texto no estructurado           | El fallback se activa automáticamente; revisar logs                         |

---

## Glosario

| Término                     | Definición                                                                                                                                   |
| ---------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| **Micronaje (µ)**     | Medida del diámetro de la fibra de lana en micrómetros. Menor número = fibra más fina y costosa.                                          |
| **EMI**                | Eastern Market Indicator — índice de referencia del mercado de lana australiano.                                                            |
| **AUD/USD**            | Tipo de cambio dólar australiano / dólar americano.                                                                                         |
| **EMA**                | Exponential Moving Average — promedio ponderado que da más peso a datos recientes.                                                          |
| **Percentil**          | Posición relativa de un valor en su historia. Percentil 20 = más barato que el 80 % del historial.                                          |
| **Basis points (bps)** | Centésimas de porcentaje. 100 bps = 1 %. Se usa para medir premios de proveedor.                                                             |
| **Lead time**          | Tiempo entre la orden de compra y la recepción del material.                                                                                 |
| **Herfindahl (HHI)**   | Índice de concentración: suma de cuadrados de participaciones. 1.0 = monopolio, < 0.15 = mercado competitivo.                               |
| **Circuit breaker**    | Mecanismo que "corta" las llamadas a un servicio externo cuando falla repetidamente, para evitar degradar el pipeline.                        |
| **LoRA**               | Low-Rank Adaptation — técnica de fine-tuning que modifica solo una fracción de los parámetros del modelo, reduciendo costo computacional. |
| **SFT**                | Supervised Fine-Tuning — entrenamiento de LLM con pares de entrada/salida etiquetados.                                                       |
| **Fallback**           | Mecanismo de respaldo: si el método principal falla, se usa una alternativa automáticamente.                                                |
| **Walk-forward**       | Método de validación temporal: se entrena con el pasado y se evalúa con el futuro, avanzando en el tiempo.                                 |
| **Leakage temporal**   | Error metodológico donde se usan datos futuros para calcular features del presente. Este sistema lo evita.                                   |

---

## Manual Operativo Total (para personas y para AI)

Esta seccion esta pensada como **especificacion ejecutable**: describe como funciona WoolAdvisor de extremo a extremo sin necesidad de leer el codigo fuente.

### 1) En una frase (no tecnica)

WoolAdvisor toma datos historicos y operativos de compras de lana, calcula una senal por micronaje (BUY/HOLD/WAIT), propone cuantos kilos comprar y entrega un reporte ejecutivo en espanol listo para direccion.

### 2) En una frase (tecnica)

WoolAdvisor es un pipeline determinista por etapas (ingesta -> features mercado -> features operativas -> decision engine -> allocator -> narrator -> salida JSON), con backtest/calibracion opcionales y backend de decision intercambiable (`rules`, `ml`, `llmft`) con fallback robusto.

### 3) Roles de usuario y que les importa

| Perfil              | Lo que necesita                                           | Seccion recomendada              |
| ------------------- | --------------------------------------------------------- | -------------------------------- |
| Direccion / Compras | Recomendacion final, riesgo, costo total, narrativa       | Resumen ejecutivo + reporte JSON |
| Analista de compras | Por que salio BUY/HOLD/WAIT y cuantos kg                  | F6-F8 +`signals.csv` + reporte |
| Data/BI             | Calidad de datos, trazabilidad y outputs intermedios      | F0-F5 + contratos de datos       |
| MLOps / IA          | Entrenamiento, inferencia, fallback, variables de entorno | F10-F11 + matriz de parametros   |
| Auditoria           | Reproducibilidad, reglas, umbrales, evidencia             | Configuracion + logs + backtest  |

### 4) Principios de diseno del sistema

1. **Determinismo operativo:** mismos inputs y misma config deben producir mismas salidas en `rules` y `ml`.
2. **Sin leakage temporal:** las features de semana `t` no usan informacion futura.
3. **Explicabilidad obligatoria:** cada senal incluye factores clave.
4. **Seguridad narrativa:** el narrador no puede cambiar numeros de negocio (senal, confianza, kg).
5. **Resiliencia:** backend `llmft` nunca rompe el pipeline; cae a ML y luego a reglas.

---

## Arquitectura Logica Sin Codigo

### Flujo conceptual

1. **Extraccion** de fuentes Excel corporativas.
2. **Estandarizacion** de columnas y fechas.
3. **Construccion de series semanales USD** por micronaje.
4. **Feature engineering de mercado** (tendencia, volatilidad, valor relativo, FX).
5. **Feature engineering operativo** (consumo, frecuencia, lead time, concentracion proveedor, premium).
6. **Motor de decision** por micronaje y semana.
7. **Asignacion de volumen** en lotes (22,000 kg por default).
8. **Narrativa ejecutiva en espanol** con validacion de integridad.
9. **Persistencia de outputs** y resumen de consola.
10. **Evaluacion economica opcional** (backtest/calibracion).

### Frontera de responsabilidad por capa

| Capa                | Entrada                           | Salida                                                                      | Quien la consume             |
| ------------------- | --------------------------------- | --------------------------------------------------------------------------- | ---------------------------- |
| Ingesta             | Excel crudos                      | `master_weekly_usd.csv`, `ops_purchases.csv`, `pending_contracts.csv` | Features                     |
| Features mercado    | master semanal                    | `market_features.csv`                                                     | Decision engines             |
| Features operativas | ops + market                      | `ops_features.csv`, `purchase_analysis.csv`                             | Decision engines + allocator |
| Senales             | market + ops                      | `signals.csv`                                                             | allocator, backtest, report  |
| Asignacion          | senales + ops + pending + precios | objeto asignacion                                                           | narrador                     |
| Narrativa           | decision JSON                     | `report_YYYY-MM-DD_HHMMSS.json`                                           | direccion/operacion          |
| Evaluacion          | senales + historicos              | `backtest_results.json`, `backtest_detail.csv`, calibraciones           | analisis/ajuste              |

---

## Runbooks de Terminal (PowerShell, paso a paso)

> Todos los comandos se ejecutan desde `C:\Users\alexm\projects\Novalan`.

### A) Primera ejecucion en maquina nueva

```powershell
cd C:\Users\alexm\projects\Novalan
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.run.weekly_run --dry-run
```

Objetivo: validar que el pipeline corre sin persistir salidas finales.

### B) Corrida semanal estandar (produccion operativa)

```powershell
cd C:\Users\alexm\projects\Novalan
.venv\Scripts\Activate.ps1
python -m src.run.weekly_run
```

Salida esperada:

- `data/processed/*.csv` actualizados
- `data/output/report_YYYY-MM-DD_HHMMSS.json`
- `logs/run_YYYY-MM-DD.log`
- resumen en consola por micronaje

### C) Corrida por fecha historica

```powershell
python -m src.run.weekly_run --date 2026-02-13
```

Uso tipico: reproducir una recomendacion pasada para auditoria o analisis.

### D) Corrida con backtest

```powershell
python -m src.run.weekly_run --backtest
```

Agrega:

- `data/output/backtest_results.json`
- `data/output/backtest_detail.csv`

### E) Entrenar modelo ML y luego correr

```powershell
python -m src.run.weekly_run --train-ml --dry-run
python -m src.run.weekly_run --decision-backend ml
```

### F) Ejecutar con backend LLM fine-tuned (F11)

```powershell
$env:WOOL_LLMFT_PROVIDER = "ollama"
$env:WOOL_LLMFT_MODEL = "wooladvisor-ft"
$env:WOOL_LLMFT_BASE_URL = "http://127.0.0.1:11434"
python -m src.run.weekly_run --decision-backend llmft --backtest
```

### G) Calibrar parametros del motor de reglas

```powershell
python -m src.eval.calibrate --n-samples 200
```

Genera:

- `data/output/calibration_results.csv`
- `data/output/sensitivity_analysis.csv`

---

## Referencia Exhaustiva de Parametros CLI

### Comando principal: `python -m src.run.weekly_run`

| Flag                   | Tipo    | Default   | Valores validos                             | Efecto                                |
| ---------------------- | ------- | --------- | ------------------------------------------- | ------------------------------------- |
| `--date`             | `str` | `None`  | `YYYY-MM-DD` existente en `signals.csv` | fuerza fecha de reporte               |
| `--backtest`         | bool    | `False` | presencia del flag                          | ejecuta paso 7.5 y 7.6                |
| `--dry-run`          | bool    | `False` | presencia del flag                          | no guarda outputs finales ni logs     |
| `--decision-backend` | `str` | `rules` | `rules`, `ml`, `llmft`                | define motor de senales               |
| `--train-ml`         | bool    | `False` | presencia del flag                          | entrena F10 antes del paso de senales |

### Comando de calibracion: `python -m src.eval.calibrate`

| Flag            | Tipo    | Default | Efecto                                   |
| --------------- | ------- | ------- | ---------------------------------------- |
| `--n-samples` | `int` | `200` | cantidad de muestras aleatorias de pesos |

---

## Matriz de Variables de Entorno

### Narrador (F8)

| Variable                    | Default                      | Uso                                    |
| --------------------------- | ---------------------------- | -------------------------------------- |
| `ANTHROPIC_API_KEY`       | vacio                        | habilita proveedor Anthropic           |
| `OPENAI_API_KEY`          | vacio                        | habilita proveedor OpenAI              |
| `NARRATOR_MODEL`          | `claude-sonnet-4-20250514` | modelo para narracion                  |
| `OPENAI_REASONING_EFFORT` | vacio                        | en GPT-5:`low`, `medium`, `high` |

Ejemplo recomendado en `.env` para usar OpenAI:

```dotenv
OPENAI_API_KEY=sk-proj-...
NARRATOR_MODEL=gpt-5.2-pro-2025-12-11
OPENAI_REASONING_EFFORT=high
```

### LLM fine-tuned (F11)

| Variable                         | Default                             | Rango/Valores                     | Uso                                    |
| -------------------------------- | ----------------------------------- | --------------------------------- | -------------------------------------- |
| `WOOL_LLMFT_PROVIDER`          | `ollama`                          | `ollama`, `openai_compatible` | proveedor de inferencia                |
| `WOOL_LLMFT_MODEL`             | sin default util                    | string no vacio                   | nombre del modelo                      |
| `WOOL_LLMFT_BASE_URL`          | `http://127.0.0.1:11434` (ollama) | URL                               | endpoint base                          |
| `WOOL_LLMFT_API_KEY`           | vacio                               | string                            | auth para `openai_compatible`        |
| `WOOL_LLMFT_TIMEOUT_SEC`       | `8`                               | 1-120                             | timeout por llamada                    |
| `WOOL_LLMFT_CB_ENABLED`        | `true`                            | bool                              | activa circuit breaker                 |
| `WOOL_LLMFT_CB_FAIL_THRESHOLD` | `3`                               | entero >=1                        | fallas consecutivas para abrir breaker |
| `WOOL_LLMFT_CB_COOLDOWN_SEC`   | `60`                              | float >=1                         | tiempo de enfriamiento                 |

### Precedencia de variables (`.env` vs sesion)

`weekly_run` y `narrator` cargan `.env` usando `os.environ.setdefault(...)`, por lo que:

1. si la variable ya existe en la sesion de PowerShell, **se respeta**;
2. si no existe, toma valor desde `.env` (si esta definido).

---

## Contrato de Datos de Entrada

### Fuentes esperadas (configurables en `config/project.yaml`)

| Clave                                  | Archivo esperado                   |
| -------------------------------------- | ---------------------------------- |
| `market.source_files.base_datos`     | `Analisis_precio_de_Lana.xlsx`   |
| `market.source_files.indicadores`    | `Analisis_Indicadores.xlsx`      |
| `market.source_files.confirmaciones` | `CONTROL_DE_CONFIRMACIONES.xlsx` |

### Hojas Excel usadas por el pipeline

| Archivo                            | Hoja               | Uso                            |
| ---------------------------------- | ------------------ | ------------------------------ |
| `Analisis_precio_de_Lana.xlsx`   | `BaseDatos`      | serie principal mercado        |
| `Analisis_precio_de_Lana.xlsx`   | `Tabla(Precios)` | relleno/cross-check USD 17-22  |
| `Analisis_Indicadores.xlsx`      | `Indicadores`    | respaldo `audusd`, `emi_*` |
| `CONTROL_DE_CONFIRMACIONES.xlsx` | `LPeinado`       | compras historicas             |
| `CONTROL_DE_CONFIRMACIONES.xlsx` | `Fuhrmann`       | contratos pendientes           |

### Mapeo de micronajes NOVALAN -> bucket de mercado (config)

El sistema usa `micron_bucket_map` en `project.yaml`. Ejemplo vigente:

- `16.5 -> 17`
- `17.5 -> 17`
- `18.5 -> 18`
- `19.5 -> 19`
- `20.5 -> 20`
- `21.0 -> 21`
- `21.5 -> 21`
- `22.5 -> 22`
- `23.5 -> 23`
- `24.5 -> 24`
- `25.5 -> 25`

> Nota: el mercado target principal del pipeline actual se evalua en 17-23 micrones, pero el mapa admite valores adicionales para limpieza/normalizacion de compras.

---

## Contrato de Datos de Salida

### `data/processed/signals.csv` (contrato minimo)

Columnas obligatorias validadas por pipeline:

- `date`
- `micron`
- `signal` (`BUY|HOLD|WAIT`)
- `confidence_pct` (30-95)
- `total_score` (0.0-1.0)
- `key_factors_json`

### `data/output/report_YYYY-MM-DD_HHMMSS.json` (estructura de negocio)

Campos de nivel superior:

- `report_date`
- `generated_at`
- `model_used`
- `executive_summary_es`
- `market_context_es`
- `data_coverage_es`
- `signal_diagnostics_es`
- `risk_watchouts_es`
- `recommended_actions_es`
- `analysis_context`
- `signals` (lista)
- `total_recommended_kg`
- `total_estimated_cost_usd`

Cada item de `signals` contiene:

- `micron`
- `signal`
- `confidence_pct`
- `reasoning_es`
- `key_factors`
- `recommended_kg`
- `urgency`
- `estimated_cost_usd`

### Integridad narrativa (regla critica)

Antes de aceptar salida LLM, se verifica preservacion de:

- `signal`
- `confidence_pct`
- `recommended_kg`
  por micronaje.

Si falla, el resultado del LLM se descarta y entra fallback.

---

## Especificacion del Fallback (Decision y Narrativa)

### F11: fallback en motor de senales (`--decision-backend llmft`)

Orden:

1. LLM fine-tuned (`predict_signal`)
2. fallback a ML tabular (`signal_model.joblib`) si existe
3. fallback a reglas (`RulesEngine`) siempre

### Circuit breaker (F11)

- se abre tras `WOOL_LLMFT_CB_FAIL_THRESHOLD` fallas consecutivas;
- mientras esta abierto, no llama al LLM y usa fallback directo;
- se cierra tras `WOOL_LLMFT_CB_COOLDOWN_SEC`;
- cada corrida reinicia estado del breaker.

Metricas internas reportadas:

- cobertura sin fallback (`coverage_no_fallback_pct`)
- latencia media (`avg_latency_ms`)
- eventos de apertura (`circuit_breaker_open_events`)
- llamadas omitidas (`circuit_breaker_skipped_calls`)

### F8: fallback narrativo

Orden:

1. Anthropic (si hay API key)
2. OpenAI (si hay API key)
3. Ollama local
4. plantilla local deterministic fallback

---

## Observabilidad, Logs y Evidencia

### Logs de corrida

- archivo por fecha: `logs/run_YYYY-MM-DD.log` (excepto `--dry-run`)
- formato: timestamp + paso + estado + duracion

### Evidencia de calidad de ingesta

`build_master` imprime:

- rango temporal por fuente
- NaN por columna
- huecos semanales
- estadisticas de precios
- micronajes no mapeados

### Evidencia de rendimiento de decision

Con `--backtest`:

- costo promedio por estrategia
- ahorro vs naive y vs actual
- estabilidad de senal
- precision de BUY en ventana futura

---

## Matriz de Modos de Ejecucion (que activa cada uno)

| Modo                         | Paso 45 ML  | Paso 5 senales  | Paso 75 backtest | Paso 76 eval F11 | Guardado final |
| ---------------------------- | ----------- | --------------- | ---------------- | ---------------- | -------------- |
| default                      | no          | `rules`       | no               | no               | si             |
| `--decision-backend ml`    | no          | `ml`          | opcional         | no               | si             |
| `--decision-backend llmft` | no          | `llmft`       | opcional         | si (si backtest) | si             |
| `--train-ml`               | si          | backend elegido | opcional         | segun backend    | si             |
| `--dry-run` + cualquiera   | segun flags | segun flags     | segun flags      | segun flags      | no             |

---

## Guia Rapida de Diagnostico por Sintoma

### 1) Falla por fecha no encontrada

Sintoma: `Fecha YYYY-MM-DD no encontrada en signals.csv`

- revisar fechas disponibles en `data/processed/signals.csv`
- correr sin `--date` para usar ultima fecha valida

### 2) Backend ML falla

Sintoma: falta `signal_model.joblib`

- ejecutar `python -m src.run.weekly_run --train-ml --dry-run`
- confirmar archivo `data/output/ml/signal_model.joblib`

### 3) Backend LLMFT lento o inestable

- bajar timeout de red no ayuda si el modelo es lento; primero validar endpoint
- ajustar circuit breaker para proteger corrida:

```powershell
$env:WOOL_LLMFT_CB_FAIL_THRESHOLD = "2"
$env:WOOL_LLMFT_CB_COOLDOWN_SEC = "120"
```

### 4) Narrador no responde con API

- verificar variable API key en sesion
- validar dependencia (`anthropic` u `openai`)
- si todo falla, el sistema debe regresar reporte por plantilla

---

## Checklist Operativo Semanal (recomendado)

1. Verificar llegada de nuevos Excel en `data/raw`.
2. Ejecutar `weekly_run` en `--dry-run`.
3. Revisar que no existan pasos `ERROR`.
4. Ejecutar corrida normal (sin `--dry-run`).
5. Inspeccionar `report_YYYY-MM-DD_HHMMSS.json`.
6. (Opcional) Ejecutar con `--backtest` para monitoreo de desempeno.
7. Versionar resultados y cambios de config cuando aplique.

---

## Notas Para Agentes AI (lectura automatizada)

Si este README se usa como contexto para otro modelo:

- considerar `weekly_run` como **orquestador oficial**;
- tratar `project.yaml`, `rules.yaml`, `backtest.yaml` como **fuente de verdad de parametros**;
- respetar que `signals.csv` debe cumplir contrato de 6 columnas minimas;
- respetar que la narrativa no puede alterar numeros de decision;
- usar `--dry-run` para validaciones sin efectos de persistencia final;
- al documentar resultados, diferenciar claramente:
  - decision backend (`rules|ml|llmft`)
  - si hubo fallback
  - periodo evaluado en backtest
  - configuracion activa de pesos/umbrales.

Con esto, un AI puede explicar arquitectura, operacion y diagnostico de WoolAdvisor sin abrir codigo.
