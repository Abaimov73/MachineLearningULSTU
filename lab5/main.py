import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, AffinityPropagation, SpectralClustering
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import PCA

# чтение файла
cols = [
 "species","A.CAPAS_DEL_CORTEX","A.CAPA_INTERNA_DEL_CORTEX","A.CORTEX",
 "A.CORTEX_FIBROSO","A.CORTEX_SOLO_DE_ESPICULAS_TANGENCIALES",
 "A.CUERPOS_EXTRANOS_EN_EL_CORTEX","A.GROSOR_DEL_CORTEX",
 "A.HACES_DE_ESPICULAS_PRINCIPALES_EN_POMPON_EN_EL_CORTEX",
 "A.TILOSTILOS_ADICIONALES_COANOSOMA","B.NUMERO_DE_TIPOS_DE_MEGASCLERAS",
 "C.TIPO_ESPICULA_PRINCIPAL_DIACTINA_TUBERCULADA","C.TIPO_ESPICULA_PRINCIPAL_ESTILO",
 "C.TIPO_ESPICULA_PRINCIPAL_ESTILOS_2_TAMANOS","C.TIPO_ESPICULA_PRINCIPAL_ESTILO_TILOSTILO",
 "C.TIPO_ESPICULA_PRINCIPAL_ESTRONGILOXA","C.TIPO_ESPICULA_PRINCIPAL_OXAS",
 "C.TIPO_ESPICULA_PRINCIPAL_TILOSTILO","D.ESPICULA_PRINCIPAL_ESTILO",
 "D.ESPICULA_PRINCIPAL_TILOSTILO","D.FORMA_BASE_TILOSTILO_PRINCIPAL",
 "E.DISPOSICION_MEGASCLERAS_ECTOSOMICAS_EN_EL_ECTOSOMA",
 "E.FORMA_BASE_TILOSTILO_ECTOSOMICO","E.FORMA_MEGASCLERA_ECTOSOMICA",
 "E.TIPO_MEGASCLERA_ECTOSOMICA","F.TIPO_DE_EXOSTILO",
 "G.FORMA_MEGASCLERA_INTERMEDIARIA","G.TIPO_MEGASCLERA_INTERMEDIARIA",
 "H.LONGITUD_MEGASCLERAS","I.MICROSCLERAS","I.TIPO_MICROSCLERA",
 "J.ASTER","J.DIAMETRO_ESFERASTER","J.TIPO_DE_ASTER","J.TIPO_DE_DIPLASTER",
 "J.TIPO_DE_ESFERASTER","K.FORMA_FINAL","L.NUMERO_DE_PAPILAS","L.PAPILAS",
 "M.COLOR","N.SUPERFICIE","O.DISPOSICION_ESPICULAR_ESQUELETO",
 "P.ALOJA_CANGREJO_ERMITANO","P.PERFORANTE","P.PSEUDORAICES","P.SUSTRATO"
]

data = pd.read_csv("sponge.data", header=None, names=cols, na_values=["?"])
X_raw = data.drop(columns=["species"])

numeric_cols = ["A.GROSOR_DEL_CORTEX", "H.LONGITUD_MEGASCLERAS", "L.NUMERO_DE_PAPILAS"]
cat_cols = [c for c in X_raw.columns if c not in numeric_cols]

# масштабирование признаков
preprocessor = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("sc",  StandardScaler())]), numeric_cols),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="UNKNOWN")),
                      ("oh",  OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
])

scaled_data = preprocessor.fit_transform(X_raw)   # sparse matrix
if hasattr(scaled_data, "toarray"):
    scaled_data = scaled_data.toarray()            # -> dense numpy array
print(f"Размерность матрицы признаков: {scaled_data.shape}")

# 2D-проекция для визуализации
X_2d = PCA(n_components=2, random_state=42).fit_transform(scaled_data)

# K-MEANS
best_silhouette = -1
best_n_clusters = None
best_kmeans = None

for n_clusters in range(2, 11):
    kmeans = KMeans(n_clusters=n_clusters, init="k-means++", n_init=10, random_state=42)
    labels = kmeans.fit_predict(scaled_data)
    silhouette_avg = silhouette_score(scaled_data, labels)
    if silhouette_avg > best_silhouette:
        best_silhouette = silhouette_avg
        best_n_clusters = n_clusters
        best_kmeans = kmeans

print(f"KMeans: Best Silhouette Score: {best_silhouette:.4f} with {best_n_clusters} clusters.")

plt.figure(figsize=(10, 7))
plt.scatter(X_2d[:, 0], X_2d[:, 1], c=best_kmeans.labels_, cmap="viridis")
plt.title("KMeans Clustering with Best Number of Clusters")
plt.xlabel("Principal Component 1"); plt.ylabel("Principal Component 2")
plt.colorbar(label="Cluster ID")
plt.show()

# AFFINITY PROPAGATION
best_silhouette = -1
best_pref_q = None
best_ap = None

S = cosine_similarity(scaled_data)

for pref_q in range(10, 100, 10):
    preference = np.percentile(S, pref_q)
    ap = AffinityPropagation(affinity="precomputed", preference=preference,
                             damping=0.9, random_state=42).fit(S)
    labels = ap.labels_
    if len(set(labels)) < 2:
        continue
    silhouette_avg = silhouette_score(scaled_data, labels)
    if silhouette_avg > best_silhouette:
        best_silhouette = silhouette_avg
        best_pref_q = pref_q
        best_ap = ap

print(f"AffinityPropagation: Best Silhouette Score: {best_silhouette:.4f} "
      f"with preference_q={best_pref_q}, clusters={len(set(best_ap.labels_))}")

plt.figure(figsize=(10, 7))
plt.scatter(X_2d[:, 0], X_2d[:, 1], c=best_ap.labels_, cmap="viridis")
plt.title("Affinity Propagation with Best Parameters")
plt.xlabel("Principal Component 1"); plt.ylabel("Principal Component 2")
plt.colorbar(label="Cluster ID")
plt.show()

# SPECTRAL CLUSTERING
best_silhouette = -1
best_n_clusters = None
best_spectral_clustering = None

for n_clusters in range(2, 11):
    spectral_clustering = SpectralClustering(
        n_clusters=n_clusters, assign_labels="discretize",
        affinity="nearest_neighbors", n_neighbors=10, random_state=42)
    labels = spectral_clustering.fit_predict(scaled_data)
    silhouette_avg = silhouette_score(scaled_data, labels)
    if silhouette_avg > best_silhouette:
        best_silhouette = silhouette_avg
        best_n_clusters = n_clusters
        best_spectral_clustering = spectral_clustering

print(f"SpectralClustering: Best Silhouette Score: {best_silhouette:.4f} "
      f"with {best_n_clusters} clusters")

plt.figure(figsize=(10, 7))
plt.scatter(X_2d[:, 0], X_2d[:, 1], c=best_spectral_clustering.labels_, cmap="viridis")
plt.title("Spectral Clustering with Best Parameters")
plt.xlabel("Principal Component 1"); plt.ylabel("Principal Component 2")
plt.colorbar(label="Cluster ID")
plt.show()
