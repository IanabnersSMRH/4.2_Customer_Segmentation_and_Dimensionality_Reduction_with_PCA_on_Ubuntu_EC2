import os
import boto3
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------
# 0. Configuración de salida y AWS S3
# ---------------------------------------------------------
OUTPUT_DIR = "artifacts_segmentacion"
os.makedirs(OUTPUT_DIR, exist_ok=True)

SUBIR_A_S3 = True  # Pon en False si solo quieres guardar en local
BUCKET_NAME = "my-academy-bucket"  # Verifica el nombre exacto de tu bucket
REGION_NAME = "us-east-1"
S3_PREFIX = "practica_4_2/"

# boto3 tomará automáticamente las credenciales desde ~/.aws/credentials
s3_client = boto3.client(
    "s3",
    aws_access_key_id="My-Key-ID",
    aws_secret_access_key="My-Secret-Key",
    aws_session_token="My-Session-Token",
    region_name="us-east-1",
)
BUCKET_NAME = "my-academy-bucket"

# ---------------------------------------------------------
# 1. Simulación de dataset multivariado de clientes
# ---------------------------------------------------------
X_raw, _ = make_blobs(
    n_samples=1200,
    n_features=6,
    centers=4,
    cluster_std=1.2,
    random_state=42,
)
COLUMNAS = [
    "Gasto_Anual",
    "Num_Pedidos",
    "Tiempo_Navegacion",
    "Devoluciones",
    "Soporte_Tickets",
    "Antiguedad",
]
df_clientes = pd.DataFrame(X_raw, columns=COLUMNAS)

# ---------------------------------------------------------
# 2. Estandarización de variables (Z-score scaling)
# ---------------------------------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_clientes)

# ---------------------------------------------------------
# 3. Evaluación de K (de 2 a 5) con métricas e inercia
# ---------------------------------------------------------
resultados_k = []
for k in range(2, 6):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    lbls = km.fit_predict(X_scaled)
    resultados_k.append(
        {
            "K": k,
            "Inercia": km.inertia_,
            "Silhouette": silhouette_score(X_scaled, lbls),
            "Davies-Bouldin": davies_bouldin_score(X_scaled, lbls),
            "Calinski-Harabasz": calinski_harabasz_score(X_scaled, lbls),
        }
    )

df_metricas = pd.DataFrame(resultados_k)
best_k = int(df_metricas.loc[df_metricas["Silhouette"].idxmax(), "K"])

# Gráfica 1: Codo (Inercia) y Coeficiente de Silueta
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

axes[0].plot(df_metricas["K"], df_metricas["Inercia"], marker="o")
axes[0].set_title("Método del Codo (Inercia)")
axes[0].set_xlabel("Número de clusters (K)")
axes[0].set_ylabel("Inercia")
axes[0].grid(True, linestyle="--", alpha=0.5)

axes[1].plot(df_metricas["K"], df_metricas["Silhouette"], marker="s")
axes[1].axvline(best_k, linestyle="--", label=f"Mejor K = {best_k}")
axes[1].set_title("Coeficiente de Silueta por K")
axes[1].set_xlabel("Número de clusters (K)")
axes[1].set_ylabel("Silhouette Score")
axes[1].legend()
axes[1].grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
elbow_sil_path = os.path.join(OUTPUT_DIR, "elbow_silhouette.png")
plt.savefig(elbow_sil_path, dpi=150)
plt.close()

# ---------------------------------------------------------
# 4. Modelo final de K-Means con K óptimo
# ---------------------------------------------------------
kmeans_final = KMeans(n_clusters=best_k, random_state=42, n_init=10)
clusters_finales = kmeans_final.fit_predict(X_scaled)
df_clientes["Cluster"] = clusters_finales

# ---------------------------------------------------------
# 5. Reducción a 2D con PCA y visualización
# ---------------------------------------------------------
pca_final = PCA(n_components=2, random_state=42)
X_pca_2d = pca_final.fit_transform(X_scaled)
centroides_2d = pca_final.transform(kmeans_final.cluster_centers_)

varianza_pct = np.sum(pca_final.explained_variance_ratio_) * 100

plt.figure(figsize=(8, 6))
scatter = plt.scatter(
    X_pca_2d[:, 0],
    X_pca_2d[:, 1],
    c=clusters_finales,
    cmap="tab10",
    alpha=0.75,
    s=25,
)
plt.scatter(
    centroides_2d[:, 0],
    centroides_2d[:, 1],
    c="black",
    marker="X",
    s=140,
    label="Centroides",
)
plt.title(f"Segmentación en 2D con PCA (K={best_k} | Var. exp.: {varianza_pct:.2f}%)")
plt.xlabel("Componente Principal 1 (PC1)")
plt.ylabel("Componente Principal 2 (PC2)")
plt.colorbar(scatter, label="Cluster")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()

pca_plot_path = os.path.join(OUTPUT_DIR, "pca_clusters.png")
plt.savefig(pca_plot_path, dpi=150)
plt.close()

# ---------------------------------------------------------
# 6. Serialización de artefactos (.pkl)
# ---------------------------------------------------------
scaler_path = os.path.join(OUTPUT_DIR, "scaler_clientes.pkl")
kmeans_path = os.path.join(OUTPUT_DIR, "modelo_kmeans_clientes.pkl")
pca_path = os.path.join(OUTPUT_DIR, "pca_clientes.pkl")

joblib.dump(scaler, scaler_path)
joblib.dump(kmeans_final, kmeans_path)
joblib.dump(pca_final, pca_path)

# ---------------------------------------------------------
# 7. Reporte en consola
# ---------------------------------------------------------
print("=== PIPELINE COMPLETO DE ANÁLISIS NO SUPERVISADO EN UBUNTU EC2 ===")
print("\n--- Evaluaciones para Selección de K ---")
print(df_metricas.to_string(index=False))
print(f"\n-> Número Óptimo de Clusters Seleccionado: K = {best_k}")

print("\n--- Métricas del Modelo Final Seleccionado ---")
print(f"Coeficiente de Silueta:   {silhouette_score(X_scaled, clusters_finales):.4f}")
print(f"Índice Davies-Bouldin:    {davies_bouldin_score(X_scaled, clusters_finales):.4f}")
print(f"Índice Calinski-Harabasz: {calinski_harabasz_score(X_scaled, clusters_finales):.4f}")
print(f"Varianza Explicada por PCA 2D: {varianza_pct:.2f}%")

print("\n--- Promedio por Clúster (escala original) ---")
print(df_clientes.groupby("Cluster").mean().round(2).to_string())

print(f"\n-> Artefactos guardados en '{OUTPUT_DIR}/'")

# ---------------------------------------------------------
# 8. Subida a AWS S3
# ---------------------------------------------------------
if SUBIR_A_S3:
    archivos = [
        scaler_path,
        kmeans_path,
        pca_path,
        elbow_sil_path,
        pca_plot_path,
    ]
    for ruta_local in archivos:
        nombre_archivo = os.path.basename(ruta_local)
        s3_client.upload_file(ruta_local, BUCKET_NAME, f"{S3_PREFIX}{nombre_archivo}")
        print(f"Subido a s3://{BUCKET_NAME}/{S3_PREFIX}{nombre_archivo}")