# Residual API

API académica para estimar cloro residual a partir de provincia, distrito, prestador y periodo.

## Preparar el entorno

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Entrenar el modelo de demostracion

El archivo de datos no se incluye en el repositorio. Ejecuta el evaluador con la ruta local al Excel:

```bash
python train_model.py ~/Descargas/cloro_residual_mi_cole_0.xlsx --save-model
```

El script reserva los últimos cuatro meses para prueba y compara el MAE con una referencia que siempre predice la media del conjunto de entrenamiento. Solo guarda el pipeline y los catálogos si supera esa referencia. El Excel y el modelo local están excluidos de Git.

## Ejecutar la API

```bash
uvicorn main:app --reload
```

La comprobación de salud está disponible en `/health`; las opciones del formulario, en `GET /api/catalogos`; la estimación, en `POST /api/prediccion`; y la documentación interactiva, en `/docs`.

La petición de predicción usa este JSON:

```json
{
	"provincia": "GRAU",
	"distrito": "MAMARA",
	"prestador": "UGM MUNICIPAL",
	"periodo": "2026-10"
}
```

La respuesta contiene `prediccion_clo_resid` en `mg/L` y una nota que identifica el resultado como estimación académica. El frontend Vite usa un proxy hacia `http://127.0.0.1:8000`; cambia el destino con `RESIDUAL_API_TARGET` si la API corre en otro puerto.

La evaluación temporal observada es preliminar y no certifica precisión para decisiones de salud ni reemplaza mediciones de campo.