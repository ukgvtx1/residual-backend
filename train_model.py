"""Evalua una primera regresion temporal para cloro residual."""

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

TARGET = "clo_resid"
CATEGORICAL_FEATURES = ["nom_prov", "nom_dist", "prestador", "mes"]
NUMERIC_FEATURES = ["anio"]
REQUIRED_COLUMNS = {
    "periodo",
    "anio",
    "mes",
    "nom_prov",
    "nom_dist",
    "prestador",
    TARGET,
}


def cargar_datos(ruta: Path, hoja: str) -> pd.DataFrame:
    datos = pd.read_excel(ruta, sheet_name=hoja)
    datos.columns = datos.columns.str.strip().str.lower()

    faltantes = REQUIRED_COLUMNS - set(datos.columns)
    if faltantes:
        raise ValueError(f"Faltan columnas requeridas: {', '.join(sorted(faltantes))}")

    datos["periodo"] = pd.PeriodIndex(datos["periodo"].astype(str), freq="M")
    datos[TARGET] = pd.to_numeric(datos[TARGET], errors="coerce")
    datos["anio"] = pd.to_numeric(datos["anio"], errors="coerce")
    datos["mes"] = datos["mes"].astype("string")
    for columna in ("nom_prov", "nom_dist", "prestador"):
        datos[columna] = datos[columna].astype("string").str.strip().str.upper()

    columnas = [*CATEGORICAL_FEATURES, *NUMERIC_FEATURES, TARGET]
    invalidas = datos[columnas].isna().sum()
    invalidas = invalidas[invalidas > 0]
    if not invalidas.empty:
        detalle = ", ".join(
            f"{columna}: {cantidad}" for columna, cantidad in invalidas.items()
        )
        raise ValueError(f"Hay valores vacios en columnas del modelo: {detalle}")

    if datos.empty:
        raise ValueError("La hoja no contiene registros.")

    return datos


def crear_modelo() -> Pipeline:
    preprocesamiento = ColumnTransformer(
        transformers=[
            (
                "categoricas",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
            ("numericas", "passthrough", NUMERIC_FEATURES),
        ]
    )
    regresor = RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )
    return Pipeline([("preprocesamiento", preprocesamiento), ("regresor", regresor)])


def evaluar(datos: pd.DataFrame, meses_prueba: int) -> bool:
    periodos = datos["periodo"].sort_values().unique()
    if meses_prueba < 1 or meses_prueba >= len(periodos):
        raise ValueError(f"meses-prueba debe estar entre 1 y {len(periodos) - 1}.")

    primer_mes_prueba = periodos[-meses_prueba]
    entrenamiento = datos.loc[datos["periodo"] < primer_mes_prueba]
    prueba = datos.loc[datos["periodo"] >= primer_mes_prueba]
    features = [*CATEGORICAL_FEATURES, *NUMERIC_FEATURES]

    modelo_base = DummyRegressor(strategy="mean")
    modelo_base.fit(entrenamiento[features], entrenamiento[TARGET])
    prediccion_base = modelo_base.predict(prueba[features])

    modelo = crear_modelo()
    modelo.fit(entrenamiento[features], entrenamiento[TARGET])
    prediccion = modelo.predict(prueba[features])

    mae_base = mean_absolute_error(prueba[TARGET], prediccion_base)
    mae_modelo = mean_absolute_error(prueba[TARGET], prediccion)
    mejora = (mae_base - mae_modelo) / mae_base * 100 if mae_base else 0

    print(f"Registros: {len(datos)}")
    print(
        f"Entrenamiento: {len(entrenamiento)} registros hasta {primer_mes_prueba - 1}"
    )
    print(
        f"Prueba: {len(prueba)} registros en {', '.join(map(str, periodos[-meses_prueba:]))}"
    )
    print(f"MAE base (media): {mae_base:.3f} mg/L")
    print(f"MAE Random Forest: {mae_modelo:.3f} mg/L")
    print(f"Mejora frente a la base: {mejora:.1f}%")
    resultados = prueba[["periodo", TARGET]].copy()
    resultados["prediccion"] = prediccion
    resultados["prediccion_base"] = prediccion_base
    for periodo, grupo in resultados.groupby("periodo", sort=True):
        error_modelo = mean_absolute_error(grupo[TARGET], grupo["prediccion"])
        error_base = mean_absolute_error(grupo[TARGET], grupo["prediccion_base"])
        print(f"  {periodo}: MAE modelo {error_modelo:.3f}, base {error_base:.3f} mg/L")
    if mae_modelo >= mae_base:
        print(
            "Resultado: el modelo no supera la referencia; no guardar ni publicar como predictor."
        )
    else:
        print(
            "Resultado: mejora la referencia en esta prueba temporal; revisar estabilidad antes de desplegar."
        )
    return mae_modelo < mae_base


def guardar_modelo(datos: pd.DataFrame, ruta: Path) -> None:
    features = [*CATEGORICAL_FEATURES, *NUMERIC_FEATURES]
    modelo = crear_modelo()
    modelo.fit(datos[features], datos[TARGET])
    provincias = sorted(datos["nom_prov"].dropna().unique().tolist())
    distritos_por_provincia = {
        provincia: sorted(
            datos.loc[datos["nom_prov"] == provincia, "nom_dist"]
            .dropna()
            .unique()
            .tolist()
        )
        for provincia in provincias
    }
    paquete = {
        "model": modelo,
        "catalogos": {
            "provincias": provincias,
            "distritos_por_provincia": distritos_por_provincia,
            "prestadores": sorted(datos["prestador"].dropna().unique().tolist()),
        },
        "entrenado_hasta": str(datos["periodo"].max()),
    }
    ruta.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(paquete, ruta)
    print(f"Pipeline guardado en {ruta}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("excel", type=Path, help="Ruta al archivo Excel de monitoreo")
    parser.add_argument(
        "--sheet", default="in", help="Nombre de la hoja (por defecto: in)"
    )
    parser.add_argument(
        "--test-months",
        type=int,
        default=4,
        help="Cantidad de meses finales reservados para prueba (por defecto: 4)",
    )
    parser.add_argument(
        "--save-model",
        action="store_true",
        help="Guarda el pipeline completo si supera la referencia temporal",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path(__file__).resolve().parent / "models/cloro_residual.joblib",
        help="Ruta del paquete serializado",
    )
    args = parser.parse_args()
    datos = cargar_datos(args.excel, args.sheet)
    supera_referencia = evaluar(datos, args.test_months)
    if args.save_model:
        if not supera_referencia:
            parser.error("El modelo no supero la referencia; no se guardo el pipeline.")
        guardar_modelo(datos, args.model_path)


if __name__ == "__main__":
    main()
