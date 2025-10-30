import os, multiprocessing, warnings
os.environ["LOKY_MAX_CPU_COUNT"] = str(multiprocessing.cpu_count())
warnings.filterwarnings("ignore", message="Could not find the number of physical cores")



import re
import glob
import numpy as np
import pandas as pd


from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.decomposition import TruncatedSVD, LatentDirichletAllocation
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize

from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import pdist

import matplotlib.pyplot as plt




FOLDER = r"C:\Users\cwhol\OneDrive\Desktop\BU Projects\CSS 688\Week 3"


MAX_TITLES_FOR_DENDRO = 150      
N_LSA_COMPONENTS = 100           # LSA/TruncatedSVD components 
K_CLUSTERS = 8                   # KMeans clusters on LSA space
N_LDA_TOPICS = 8                 # number of LDA topics 
TOP_TERMS_PER_TOPIC = 12         # for the heatmap
RANDOM_STATE = 42

FIG_DPI = 180
TITLE_FONTSIZE = 16
LABEL_FONTSIZE = 12
TICK_FONTSIZE = 10

def find_csvs(folder):
    pattern = os.path.join(folder, "Indiegogo-*.csv")
    files = glob.glob(pattern)
    return sorted(files)

def load_titles(files):
    dfs = []
    for f in files:
        try:
            df = pd.read_csv(f, low_memory=False)
            if 'title' in df.columns:
                dfs.append(df[['title']])
            else:
                print(f"[WARN] 'title' column not in {f}. Skipping.")
        except Exception as e:
            print(f"[WARN] Could not read {f}: {e}")
    if not dfs:
        raise RuntimeError("No CSVs with a 'title' column found.")
    all_titles = pd.concat(dfs, ignore_index=True)['title'].dropna().astype(str)

    all_titles = all_titles.str.replace(r'\s+', ' ', regex=True).str.strip()
    
    all_titles = all_titles[all_titles.str.len() > 0]
    return all_titles

csv_files = find_csvs(FOLDER)
print("Files found:", csv_files)
titles = load_titles(csv_files)
print("Total titles loaded:", len(titles))


token_pattern = r"(?u)\b[a-zA-Z][a-zA-Z]+\b"

bow_vectorizer = CountVectorizer(
    stop_words='english',
    token_pattern=token_pattern,
    min_df=3,             
    max_df=0.9             
)
X_counts = bow_vectorizer.fit_transform(titles)
terms = np.array(bow_vectorizer.get_feature_names_out())
print("BoW shape:", X_counts.shape)

tfidf = TfidfTransformer()
X_tfidf = tfidf.fit_transform(X_counts)
print("TF-IDF shape:", X_tfidf.shape)


svd = TruncatedSVD(n_components=min(N_LSA_COMPONENTS, X_tfidf.shape[1]-1), random_state=RANDOM_STATE)
X_lsa = svd.fit_transform(X_tfidf)

X_lsa_norm = normalize(X_lsa)
explained = svd.explained_variance_ratio_.sum()
print(f"LSA components: {svd.n_components}, explained variance: {explained:.3f}")


kmeans = KMeans(n_clusters=K_CLUSTERS, n_init='auto', random_state=RANDOM_STATE)
labels_km = kmeans.fit_predict(X_lsa_norm)

try:
    sil = silhouette_score(X_lsa_norm, labels_km)
    print(f"Silhouette score (KMeans on LSA): {sil:.3f}")
except Exception:
    pass


lda = LatentDirichletAllocation(
    n_components=N_LDA_TOPICS,
    learning_method='batch',
    random_state=RANDOM_STATE,
    n_jobs=1
    
)
lda_doc_topic = lda.fit_transform(X_counts)       
lda_topic_word = lda.components_                   
lda_topic_word_norm = lda_topic_word / lda_topic_word.sum(axis=1, keepdims=True)


def pick_indices_for_dendrogram(labels, max_n):
    
    idxs = []
    rng = np.random.default_rng(RANDOM_STATE)
    for c in range(labels.max()+1):
        c_idxs = np.where(labels == c)[0]
        if len(c_idxs) == 0:
            continue
        take = min(max_n // (labels.max()+1), len(c_idxs))
        if take == 0:
            take = min(5, len(c_idxs)) 
        pick = rng.choice(c_idxs, size=take, replace=False)
        idxs.extend(pick.tolist())

    if len(idxs) < max_n:
        remaining = list(set(range(len(labels))) - set(idxs))
        if remaining:
            more = min(max_n - len(idxs), len(remaining))
            idxs.extend(rng.choice(remaining, size=more, replace=False).tolist())
    return np.array(sorted(idxs))

d_idxs = pick_indices_for_dendrogram(labels_km, MAX_TITLES_FOR_DENDRO)
X_d = X_lsa_norm[d_idxs, :]
titles_d = titles.iloc[d_idxs].tolist()
labels_d = labels_km[d_idxs]


Z = linkage(pdist(X_d, metric='euclidean'), method='ward')

plt.figure(figsize=(12, 7), dpi=FIG_DPI)
plt.title("Hierarchical Clustering Dendrogram (LSA space)", fontsize=TITLE_FONTSIZE)

def short_label(i):
    lab = titles_d[i]
    lab = re.sub(r'\s+', ' ', lab).strip()
    if len(lab) > 60:
        lab = lab[:57] + "..."
    return f"[C{labels_d[i]}] {lab}"

dendrogram(
    Z,
    labels=[short_label(i) for i in range(len(titles_d))],
    leaf_rotation=0,
    leaf_font_size=TICK_FONTSIZE,  
    color_threshold=None          
)
plt.xlabel("Campaign Titles (sampled)", fontsize=LABEL_FONTSIZE)
plt.ylabel("Distance", fontsize=LABEL_FONTSIZE)
plt.tight_layout()
plt.savefig(os.path.join(FOLDER, "dendrogram_lsa.png"))
plt.show()

print(f"Saved dendrogram to: {os.path.join(FOLDER, 'dendrogram_lsa.png')}")


def top_terms_per_topic(topic_word_norm, terms, topn):
    top_terms = []
    for t in range(topic_word_norm.shape[0]):
        idx = np.argsort(topic_word_norm[t])[::-1][:topn]
        top_terms.append(terms[idx])
    return top_terms

top_terms = top_terms_per_topic(lda_topic_word_norm, terms, TOP_TERMS_PER_TOPIC)

H = np.zeros((N_LDA_TOPICS, TOP_TERMS_PER_TOPIC), dtype=float)
for t in range(N_LDA_TOPICS):
    idx = np.argsort(lda_topic_word_norm[t])[::-1][:TOP_TERMS_PER_TOPIC]
    H[t, :] = lda_topic_word_norm[t, idx]

plt.figure(figsize=(max(10, TOP_TERMS_PER_TOPIC * 0.8), 0.65 * N_LDA_TOPICS + 4), dpi=FIG_DPI)
plt.imshow(H, aspect='auto')
plt.title("LDA Topics — Top Terms (weights)", fontsize=TITLE_FONTSIZE)
plt.yticks(ticks=np.arange(N_LDA_TOPICS), labels=[f"Topic {i}" for i in range(N_LDA_TOPICS)], fontsize=TICK_FONTSIZE)

plt.xticks([])  
for t in range(N_LDA_TOPICS):
    for j in range(TOP_TERMS_PER_TOPIC):
        term_txt = top_terms[t][j]
        weight = H[t, j]
        plt.text(j, t, term_txt, ha='center', va='center', fontsize=8)

plt.xlabel("Top terms per topic", fontsize=LABEL_FONTSIZE)
plt.ylabel("Topics", fontsize=LABEL_FONTSIZE)
plt.tight_layout()
plt.savefig(os.path.join(FOLDER, "lda_topics_heatmap.png"))
plt.show()

print(f"Saved heatmap to: {os.path.join(FOLDER, 'lda_topics_heatmap.png')}")

def print_cluster_top_terms(X, labels, terms, topn=10):
   
    mat = X.tocsr()
    for c in range(labels.max()+1):
        idx = np.where(labels == c)[0]
        if len(idx) == 0:
            continue
        centroid = np.asarray(mat[idx, :].mean(axis=0)).ravel()
        top_idx = centroid.argsort()[::-1][:topn]
        print(f"\nCluster {c}:")
        print(", ".join(terms[top_idx]))

print_cluster_top_terms(X_tfidf, labels_km, terms, topn=12)
