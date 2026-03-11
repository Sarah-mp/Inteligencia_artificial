import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, MinMaxScaler


def boxplot_column(df: pd.DataFrame, col: str, filename: str, title: str):
    plt.figure(figsize=(8, 4))
    plt.boxplot(df[col].dropna(), vert=False)
    plt.title(title)
    plt.xlabel(col)
    plt.grid(True, axis="x")
    plt.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close()


def main():
    # ============================================
    # TALLER 1 – EXPLORACIÓN
    # ============================================
    df = pd.read_csv("ventas_100000.csv")

    print("\n===== HEAD =====")
    print(df.head())

    print("\n===== INFO =====")
    df.info()

    print("\n===== DESCRIBE =====")
    print(df.describe(include="all"))

    print("\n===== NULOS =====")
    print(df.isnull().sum())

    print("\nDuplicados:", df.duplicated().sum())

    # ============================================
    # TALLER 2 – LIMPIEZA
    # ============================================
    df_clean = df.copy()

    # 1) Eliminar duplicados
    df_clean = df_clean.drop_duplicates()

    # 2) Corregir tipos
    df_clean["fecha"] = pd.to_datetime(df_clean["fecha"], errors="coerce")
    df_clean["precio"] = pd.to_numeric(df_clean["precio"], errors="coerce")

    # 3) Tratar nulos (eliminar filas en variables críticas)
    df_clean = df_clean.dropna(subset=["fecha", "precio", "costo", "items", "monto"])

    print("\n===== SHAPE DESPUÉS LIMPIEZA (sin outliers aún) =====")
    print(df_clean.shape)

    # ============================================
    # OUTLIERS: BOXPLOT ANTES
    # ============================================
    boxplot_column(
        df_clean,
        "monto",
        filename="boxplot_monto_antes.png",
        title="Boxplot de 'monto' ANTES de eliminar outliers"
    )
    print("\nGráfico guardado: boxplot_monto_antes.png")

    # ============================================
    # OUTLIERS: IQR (eliminación)
    # ============================================
    Q1 = df_clean["monto"].quantile(0.25)
    Q3 = df_clean["monto"].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    # Guardamos cuántos outliers detectamos
    outliers_count = ((df_clean["monto"] < lower) | (df_clean["monto"] > upper)).sum()
    print(f"\nOutliers detectados en 'monto' (IQR): {outliers_count}")
    print(f"Rango permitido: [{lower:.2f}, {upper:.2f}]")

    # Eliminar outliers
    df_clean = df_clean[(df_clean["monto"] >= lower) & (df_clean["monto"] <= upper)]

    print("\nShape después de eliminar outliers:", df_clean.shape)

    # ============================================
    # OUTLIERS: BOXPLOT DESPUÉS
    # ============================================
    boxplot_column(
        df_clean,
        "monto",
        filename="boxplot_monto_despues.png",
        title="Boxplot de 'monto' DESPUÉS de eliminar outliers"
    )
    print("Gráfico guardado: boxplot_monto_despues.png")

    # ============================================
    # TALLER 3 – FEATURE ENGINEERING
    # (Separación de fecha + mínimo 5 features)
    # ============================================
    df_clean["year"] = df_clean["fecha"].dt.year
    df_clean["month"] = df_clean["fecha"].dt.month
    df_clean["day"] = df_clean["fecha"].dt.day
    df_clean["weekday"] = df_clean["fecha"].dt.weekday  # 0=lunes

    df_clean["margen"] = df_clean["monto"] - df_clean["costo"]
    df_clean["margen_pct"] = df_clean["margen"] / df_clean["monto"].replace(0, np.nan)
    df_clean["ticket_promedio"] = df_clean["monto"] / df_clean["items"].replace(0, np.nan)

    # Eliminar columnas innecesarias
    df_clean = df_clean.drop(columns=["fecha", "pedido_id", "vendedor_id"])
    
    # limpiar NaN posibles por divisiones
    df_clean = df_clean.replace([np.inf, -np.inf], np.nan).dropna()

    print("\n===== COLUMNAS FINALES (después de limpieza + features) =====")
    print(df_clean.columns.tolist())

    print("\n===== VISTA FINAL (primeras 5 filas) =====")
    print(df_clean.head())

    # ============================================
    # TENDENCIA MENSUAL (GRÁFICO)
    # ============================================
    ventas_mensuales = df_clean.groupby("month")["monto"].sum()

    plt.figure(figsize=(8, 5))
    ventas_mensuales.plot(kind="line", marker="o")
    plt.title("Ventas Totales por Mes")
    plt.xlabel("Mes")
    plt.ylabel("Monto Total")
    plt.grid()
    plt.savefig("ventas_por_mes.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("\nGráfico guardado: ventas_por_mes.png")

    # ============================================
    # ESCALADO (REQUISITO)
    # Mostrar comparación antes vs después
    # ============================================
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()

    # Mostramos ejemplo "antes"
    print("\n===== EJEMPLO NUMÉRICO ANTES DE ESCALAR (primeras 3 filas) =====")
    print(df_clean[numeric_cols].head(3))

    # StandardScaler
    scaler_std = StandardScaler()
    df_std = df_clean.copy()
    df_std[numeric_cols] = scaler_std.fit_transform(df_clean[numeric_cols])

    print("\n===== EJEMPLO DESPUÉS StandardScaler (primeras 3 filas) =====")
    print(df_std[numeric_cols].head(3))

    # MinMaxScaler
    scaler_mm = MinMaxScaler()
    df_mm = df_clean.copy()
    df_mm[numeric_cols] = scaler_mm.fit_transform(df_clean[numeric_cols])

    print("\n===== EJEMPLO DESPUÉS MinMaxScaler (primeras 3 filas) =====")
    print(df_mm[numeric_cols].head(3))

    print("\n Escalado realizado con StandardScaler y MinMaxScaler (solo numéricas).")


if __name__ == "__main__":
    main()