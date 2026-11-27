# 4.2_Customer_Segmentation_and_Dimensionality_Reduction_with_PCA_on_Ubuntu_EC2
### Práctica 4.2: Segmentación de Clientes y Compresión con PCA en Ubuntu EC2

Pipeline completo de aprendizaje no supervisado ejecutado en una instancia **Ubuntu EC2** sobre un dataset simulado de 1,200 clientes y 6 variables de comportamiento (`make_blobs`), con escalado Z-score (`StandardScaler`), selección del número óptimo de clústeres mediante **K-Means** ($K=2..5$), reducción de dimensionalidad a 2D con **PCA**, serialización de artefactos con `joblib` y carga hacia **AWS S3**.

#### Resultados principales
- **Número óptimo de clústeres:** $K = 4$ (Silhouette: `0.6863`, Davies-Bouldin: `0.4625`, Calinski-Harabasz: `4846.2292`).
- **PCA 2D:** `87.63%` de varianza explicada.
- **Artefactos generados y subidos a S3 (`practica_4_2/`):** `scaler_clientes.pkl`, `modelo_kmeans_clientes.pkl`, `pca_clientes.pkl`, `elbow_silhouette.png` y `pca_clusters.png`.
