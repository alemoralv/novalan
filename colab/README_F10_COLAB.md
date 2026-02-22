# F10 Colab + Unsloth

Esta guia conecta WoolAdvisor con un flujo de fine-tuning en Google Colab.

## 1) Preparar dataset en local

Desde el repo:

```powershell
python -m src.run.weekly_run --train-ml --dry-run
```

Esto genera:

- `data/processed/ml_training_signals.csv`
- `data/output/sft_signal_train.jsonl`
- `data/output/sft_signal_valid.jsonl`
- `data/output/ml/signal_model.joblib` (modelo tabular baseline)

## 2) Subir repo a Colab

Opciones:

- montar Google Drive y copiar carpeta del repo, o
- clonar desde GitHub.

## 3) Instalar dependencias en Colab

```python
!pip install -U pip
!pip install unsloth "transformers>=4.45" trl datasets accelerate bitsandbytes peft
```

## 4) Ejecutar entrenamiento Unsloth

Desde notebook/terminal Colab:

```python
%cd /content/Novalan
!python colab/F10_unsloth_colab.py
```

## 5) Exportar artefactos

Se generan pesos LoRA/tokenizer en:

- `./wooladvisor-f10-unsloth/`

Puedes subirlos a Hugging Face o guardarlos en Drive.

## 6) Integracion de inferencia

Para inferencia productiva hay dos rutas:

1. `decision-backend ml` (tabular scikit-learn, ya integrado en `weekly_run`).
2. Backend LLM fine-tuned (pendiente F11): envolver checkpoint LoRA en servicio y mapear salida a schema de `signals.csv`.

