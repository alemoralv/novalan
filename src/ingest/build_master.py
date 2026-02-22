"""
Construye datasets maestros desde Excel fuente para WoolAdvisor.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MICRON_REGEX = re.compile(r"(\d+\.?\d*)\s*M", flags=re.IGNORECASE)


def load_project_config() -> dict:
    config_path = PROJECT_ROOT / "config" / "project.yaml"
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def normalize_token(value: object) -> str:
    text = str(value).strip().lower().replace("\n", " ")
    return re.sub(r"[^a-z0-9]+", "", text)


def find_column(df: pd.DataFrame, candidates: list[str]) -> str:
    normalized = {normalize_token(column): column for column in df.columns}
    for candidate in candidates:
        key = normalize_token(candidate)
        if key in normalized:
            return normalized[key]
    raise KeyError(f"No se encontro ninguna columna entre {candidates}")


def resolve_source_file(filename: str, raw_dir: Path) -> Path:
    exact_candidates = [raw_dir / filename, PROJECT_ROOT / filename]
    for path in exact_candidates:
        if path.exists():
            return path

    normalized_target = normalize_token(Path(filename).stem)
    excel_files: list[Path] = []
    excel_files.extend(raw_dir.glob("*.xlsx"))
    excel_files.extend(PROJECT_ROOT.glob("*.xlsx"))

    for file_path in excel_files:
        if normalize_token(file_path.stem) == normalized_target:
            return file_path

    for file_path in excel_files:
        stem_norm = normalize_token(file_path.stem)
        if normalized_target in stem_norm or stem_norm in normalized_target:
            return file_path

    raise FileNotFoundError(
        f"No se encontro el archivo fuente '{filename}'. "
        f"Buscado en: '{raw_dir}' y '{PROJECT_ROOT}'."
    )


def extract_micron(identificacion: object) -> float:
    if pd.isna(identificacion):
        return np.nan
    match = MICRON_REGEX.search(str(identificacion))
    if not match:
        return np.nan
    return float(match.group(1))


def map_micron_bucket(micron: float, micron_bucket_map: dict[float, int]) -> float:
    if pd.isna(micron):
        return np.nan
    return micron_bucket_map.get(float(micron), np.nan)


def to_float(series: pd.Series, zero_to_nan: bool = False) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").astype(float)
    if zero_to_nan:
        values = values.mask(values == 0, np.nan)
    return values


def to_clean_string(value: object) -> object:
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    return text if text else np.nan


def to_lote_string(value: object) -> object:
    if pd.isna(value):
        return np.nan
    numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.notna(numeric) and float(numeric).is_integer():
        return str(int(numeric))
    return str(value).strip()


def read_base_datos(path: Path, target_microns: list[int]) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name="BaseDatos", header=1)

    master = pd.DataFrame()
    master["date"] = pd.to_datetime(df["FECHA"], errors="coerce")
    master["audusd"] = to_float(df["TIPO DE CAMBIO"])
    master["emi_aud"] = pd.to_numeric(
        df[find_column(df, ["EMI\n(AUD)", "EMI (AUD)"])], errors="coerce"
    ).round().astype("Int64")
    master["emi_usd"] = to_float(df[find_column(df, ["EMI"])])

    for micron in target_microns:
        usd_col = f"{micron} MIC"
        aud_col = f"{micron} MIC\n(AUD)"
        if usd_col not in df.columns or aud_col not in df.columns:
            raise KeyError(f"Faltan columnas para micron {micron} en BaseDatos")
        master[f"mic_{micron}_aud"] = to_float(df[aud_col], zero_to_nan=True)
        master[f"mic_{micron}_usd"] = to_float(df[usd_col], zero_to_nan=True)

    master = master.dropna(subset=["date"]).drop_duplicates(subset=["date"], keep="last")
    return master.sort_values("date").reset_index(drop=True)


def read_tabla_precios(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name="Tabla(Precios)", header=1)
    date_col = find_column(df, ["Etiquetas de fila"])
    out = pd.DataFrame()
    out["date"] = pd.to_datetime(df[date_col], errors="coerce")
    out = out.dropna(subset=["date"]).copy()

    for micron in [17, 18, 19, 20, 21, 22]:
        col_name = find_column(df, [f"{micron} Mic", f"{micron} Mic "])
        out[f"mic_{micron}_usd_tbl"] = to_float(df[col_name], zero_to_nan=True)

    return out.sort_values("date").reset_index(drop=True)


def read_indicadores(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name="Indicadores", header=1)
    out = pd.DataFrame()
    out["date"] = pd.to_datetime(df["FECHA"], errors="coerce")
    out["audusd"] = to_float(df[find_column(df, ["TIPO DE CAMBIO\nAUD:USD", "TIPO DE CAMBIO"])])
    out["emi_aud"] = pd.to_numeric(df[find_column(df, ["INDICADOR AUD"])], errors="coerce").round().astype("Int64")
    out["emi_usd"] = to_float(df[find_column(df, ["INDICADOR USD"])])
    out = out.dropna(subset=["date"]).drop_duplicates(subset=["date"], keep="last")
    return out.sort_values("date").reset_index(drop=True)


def build_master_weekly_usd(
    base_df: pd.DataFrame, tabla_df: pd.DataFrame, indicadores_df: pd.DataFrame, target_microns: list[int]
) -> pd.DataFrame:
    master = base_df.copy()

    # Cross-check/fill de USD para micrones 17-22 usando la tabla pivote.
    for micron in [17, 18, 19, 20, 21, 22]:
        tbl_col = f"mic_{micron}_usd_tbl"
        market_col = f"mic_{micron}_usd"
        if tbl_col in tabla_df.columns and market_col in master.columns:
            master = master.merge(tabla_df[["date", tbl_col]], on="date", how="left")
            master[market_col] = master[market_col].combine_first(master[tbl_col])
            master = master.drop(columns=[tbl_col])

    # Indicadores como respaldo para audusd/emi.
    if not indicadores_df.empty:
        idx_ind = indicadores_df.set_index("date")
        for col in ["audusd", "emi_aud", "emi_usd"]:
            master[col] = master[col].combine_first(master["date"].map(idx_ind[col]))

        extra_dates = sorted(set(idx_ind.index) - set(master["date"]))
        if extra_dates:
            extra = indicadores_df[indicadores_df["date"].isin(extra_dates)][["date", "audusd", "emi_aud", "emi_usd"]].copy()
            for micron in target_microns:
                extra[f"mic_{micron}_aud"] = np.nan
                extra[f"mic_{micron}_usd"] = np.nan
            master = pd.concat([master, extra], ignore_index=True, sort=False)

    master = master.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)

    for micron in target_microns:
        usd_col = f"mic_{micron}_usd"
        master[f"{usd_col}_pct_chg"] = master[usd_col].pct_change(fill_method=None)
    master["emi_usd_pct_chg"] = master["emi_usd"].pct_change(fill_method=None)

    ordered_columns = ["date", "audusd", "emi_aud", "emi_usd"]
    for micron in target_microns:
        ordered_columns.extend([f"mic_{micron}_aud", f"mic_{micron}_usd"])
    ordered_columns.extend([f"mic_{micron}_usd_pct_chg" for micron in target_microns])
    ordered_columns.append("emi_usd_pct_chg")

    return master[ordered_columns]


def build_ops_purchases(path: Path, micron_bucket_map: dict[float, int]) -> tuple[pd.DataFrame, list[float]]:
    df = pd.read_excel(path, sheet_name="LPeinado", header=3)

    date_col = find_column(df, ["FECHA DE REGISTRO"])
    lote_col = find_column(df, ["LOTE"])
    contrato_col = find_column(df, ["CONTRATO"])
    proveedor_col = find_column(df, ["PROVEEDOR"])
    desc_col = find_column(df, ["DESCRIPCION DE MATERIAL"])
    id_col = find_column(df, ["IDENTIFICACIÓN", "IDENTIFICACION", "IDENTIFICACI�N"])
    precio_col = find_column(df, ["PRECIO (USD/KG)"])
    kilos_col = find_column(df, ["KILOS CONTRATO"])
    embarque_col = find_column(df, ["FECHA ESTIMADA DE EMBARQUE", "FECHA ESTIMADA DE LLEGADA"])
    llegada_col = find_column(df, ["FECHA REAL DE LLEGADA"])
    status_col = find_column(df, ["STATUS"])

    ops = pd.DataFrame()
    ops["date"] = pd.to_datetime(df[date_col], errors="coerce")
    ops["lote"] = df[lote_col].map(to_lote_string)
    ops["contrato"] = df[contrato_col].map(to_clean_string)
    ops["proveedor"] = df[proveedor_col].map(to_clean_string)
    ops["descripcion"] = df[desc_col].map(to_clean_string)
    ops["identificacion"] = df[id_col].map(to_clean_string)
    ops["precio_usd_kg"] = to_float(df[precio_col])
    ops["kilos_contrato"] = to_float(df[kilos_col])
    ops["fecha_embarque"] = pd.to_datetime(df[embarque_col], errors="coerce")
    ops["fecha_llegada"] = pd.to_datetime(df[llegada_col], errors="coerce")
    ops["status"] = df[status_col].map(to_clean_string)

    ops = ops[ops["identificacion"].fillna("").str.contains("Lana Peinada", case=False, na=False)].copy()
    ops["micron"] = ops["identificacion"].map(extract_micron)
    ops["micron_bucket"] = ops["micron"].map(lambda value: map_micron_bucket(value, micron_bucket_map))

    unmapped = sorted(ops.loc[ops["micron"].notna() & ops["micron_bucket"].isna(), "micron"].dropna().unique().tolist())

    ops = ops[ops["precio_usd_kg"].notna() & (ops["precio_usd_kg"] > 0)].copy()
    ops["lead_time_days"] = (ops["fecha_llegada"] - ops["date"]).dt.days.astype(float)
    ops = ops.sort_values("date").reset_index(drop=True)

    ordered_cols = [
        "date",
        "lote",
        "contrato",
        "proveedor",
        "descripcion",
        "identificacion",
        "micron",
        "micron_bucket",
        "precio_usd_kg",
        "kilos_contrato",
        "fecha_embarque",
        "fecha_llegada",
        "lead_time_days",
        "status",
    ]
    return ops[ordered_cols], unmapped


def build_pending_contracts(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name="Fuhrmann", header=0)
    rename_map = {
        find_column(df, ["FECHA"]): "date",
        find_column(df, ["LOTE INTERNO"]): "lote_interno",
        find_column(df, ["CONTRATO"]): "contrato",
        find_column(df, ["DESCRIPCION"]): "descripcion",
        find_column(df, ["KILOS"]): "kilos",
        find_column(df, ["FECHAS ESTIMADA EMBARQUE"]): "fecha_estimada_embarque",
    }
    pending = df.rename(columns=rename_map)[list(rename_map.values())].copy()
    pending["date"] = pd.to_datetime(pending["date"], errors="coerce")
    pending["fecha_estimada_embarque"] = pd.to_datetime(
        pending["fecha_estimada_embarque"], errors="coerce", format="mixed"
    )
    pending["kilos"] = to_float(pending["kilos"])
    return pending.sort_values("date").reset_index(drop=True)


def print_qa_report(
    base_df: pd.DataFrame,
    tabla_df: pd.DataFrame,
    indicadores_df: pd.DataFrame,
    ops_df: pd.DataFrame,
    master_df: pd.DataFrame,
    unmapped_microns: list[float],
) -> None:
    print("\n========== QA REPORT ==========")
    print(
        "Fuente BaseDatos:",
        f"filas={len(base_df)}, rango={base_df['date'].min().date()} -> {base_df['date'].max().date()}",
    )
    print(
        "Fuente Tabla(Precios):",
        f"filas={len(tabla_df)}, rango={tabla_df['date'].min().date()} -> {tabla_df['date'].max().date()}",
    )
    print(
        "Fuente Indicadores:",
        f"filas={len(indicadores_df)}, rango={indicadores_df['date'].min().date()} -> {indicadores_df['date'].max().date()}",
    )
    print(
        "Fuente LPeinado:",
        f"filas={len(ops_df)}, rango={ops_df['date'].min().date()} -> {ops_df['date'].max().date()}",
    )

    print("\nNaN por columna en master_weekly_usd:")
    print(master_df.isna().sum().to_string())

    gaps = master_df["date"].sort_values().diff().dt.days
    missing_weeks = master_df.loc[gaps > 7, "date"]
    if missing_weeks.empty:
        print("\nSemanas faltantes (huecos > 7 dias): none")
    else:
        print("\nSemanas faltantes (huecos > 7 dias):")
        for date in missing_weeks:
            print(f" - {date.date()}")

    print("\nEstadisticas precios USD por micronaje:")
    for micron in [17, 18, 19, 20, 21, 22, 23]:
        col = f"mic_{micron}_usd"
        stats = master_df[col].agg(["min", "max", "mean", "std"])
        print(
            f" {col}: min={stats['min']:.4f}, max={stats['max']:.4f}, "
            f"mean={stats['mean']:.4f}, std={stats['std']:.4f}"
        )

    print("\nops_purchases distribucion micronajes:")
    print(ops_df["micron"].value_counts(dropna=False).sort_index().to_string())
    print(
        "\nops_purchases rango precio_usd_kg:",
        f"min={ops_df['precio_usd_kg'].min():.4f}, max={ops_df['precio_usd_kg'].max():.4f}",
    )
    print("\nops_purchases lead_time_days describe:")
    print(ops_df["lead_time_days"].describe().to_string())

    if unmapped_microns:
        print("\nWARNING micronajes no mapeados:", ", ".join(str(x) for x in unmapped_microns))
    else:
        print("\nWARNING micronajes no mapeados: none")
    print("========== END QA REPORT ==========\n")


def main() -> None:
    config = load_project_config()
    raw_dir = PROJECT_ROOT / config["paths"]["raw_dir"]
    processed_dir = PROJECT_ROOT / config["paths"]["processed_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)

    source_files = config["market"]["source_files"]
    target_microns = config["market"]["target_microns"]
    micron_bucket_map = {float(key): int(value) for key, value in config["market"]["micron_bucket_map"].items()}

    base_path = resolve_source_file(source_files["base_datos"], raw_dir)
    indicadores_path = resolve_source_file(source_files["indicadores"], raw_dir)
    confirmaciones_path = resolve_source_file(source_files["confirmaciones"], raw_dir)

    base_df = read_base_datos(base_path, target_microns)
    tabla_df = read_tabla_precios(base_path)
    indicadores_df = read_indicadores(indicadores_path)
    master_df = build_master_weekly_usd(base_df, tabla_df, indicadores_df, target_microns)

    ops_df, unmapped_microns = build_ops_purchases(confirmaciones_path, micron_bucket_map)
    pending_df = build_pending_contracts(confirmaciones_path)

    master_path = processed_dir / "master_weekly_usd.csv"
    ops_path = processed_dir / "ops_purchases.csv"
    pending_path = processed_dir / "pending_contracts.csv"

    master_df.to_csv(master_path, index=False, date_format="%Y-%m-%d")
    ops_df.to_csv(ops_path, index=False, date_format="%Y-%m-%d")
    pending_df.to_csv(pending_path, index=False, date_format="%Y-%m-%d")

    print(f"Master weekly guardado en: {master_path}")
    print(f"Ops purchases guardado en: {ops_path}")
    print(f"Pending contracts guardado en: {pending_path}")

    print_qa_report(base_df, tabla_df, indicadores_df, ops_df, master_df, unmapped_microns)


if __name__ == "__main__":
    main()
