"""Experiment 0: starter notebook (DBSCAN, eps by hand). Score 0.194.

Verbatim cells 0-28 of the original notebook (MPV.ipynb), kept for reference.
They rely on notebook globals (ROOT, CACHE, meta, test_ds, results2, ...) and are NOT meant to be
run as is. Use the package instead (see README.md).
"""

# ======== original cell 0 [code] ========
# !pip install -q --only-binary=:all: "transformers==4.49.0"

# ======== original cell 1 [code] ========
import os
os.kill(os.getpid(), 9)

# ======== original cell 2 [code] ========
from google.colab import drive
drive.mount('/content/drive')

# ======== original cell 3 [code] ========
# !mkdir -p /content/animal-clef-2026
# !cp -r /content/drive/MyDrive/MPV/animal-clef-26-zcu-fav.zip /content/animal-clef-2026
# !unzip -q /content/animal-clef-2026/animal-clef-26-zcu-fav.zip -d /content/animal-clef-2026
# !rm /content/animal-clef-2026/animal-clef-26-zcu-fav.zip

# ======== original cell 4 [code] ========
# !pip install wildlife-datasets git+https://github.com/WildlifeDatasets/wildlife-tools --quiet --upgrade-strategy only-if-needed

# ======== original cell 5 [markdown] ========
# ## Dependencies import
# 
# We load all the required packages.

# ======== original cell 6 [code] ========
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torchvision.transforms as T
import timm
from transformers import AutoModel
from sklearn.cluster import DBSCAN
from wildlife_datasets.datasets import AnimalCLEF2026
from wildlife_tools.features import DeepFeatures
from wildlife_tools.similarity import CosineSimilarity

# ======== original cell 7 [markdown] ========
# ## 📊 Visualizing Data
# 
# Since `AnimalCLEF2015` is the child class of `datasets.WildlifeDataset` from [wildlife-datasets](https://github.com/WildlifeDatasets/wildlife-datasets/blob/main/wildlife_datasets/datasets/datasets.py), it inherits all its methods and attributes. Its integral part is the `transform` attribute, which performs transforms on the input images (such as converting them to torch tensors). We start with no transform.

# ======== original cell 8 [code] ========
root = '/content/animal-clef-2026'
dataset_full = AnimalCLEF2026(
    root,
    transform=None,
    load_label=True,
    factorize_label=True,
    check_files=False
)

# ======== original cell 9 [markdown] ========
# The important part of the `dataset` class is the DataFrame `metadata`, which contains information about individual images.

# ======== original cell 10 [code] ========
dataset_full.metadata.head()

# ======== original cell 11 [markdown] ========
# The column dataset shows into which of the two datasets the image belongs (see also the column species) and the split is either the train or the test set. We see that TexasHornedLizards does not have any train set, which corresponds to the real-world situation, where the database of images have been just created and needs to be divided into individuals.

# ======== original cell 12 [code] ========
dataset_full.metadata[['dataset', 'split']].value_counts(sort=False)

# ======== original cell 13 [markdown] ========
# For this purpose of this notebook, we will focus only on the test set and ignore images from the training set. We also create `datasets` corresponding to each species.

# ======== original cell 14 [code] ========
dataset_full = dataset_full.get_subset(dataset_full.df['split'] == 'test')

datasets = {}
for name in dataset_full.metadata['dataset'].unique():
    datasets[name] = dataset_full.get_subset(dataset_full.df['dataset'] == name)
datasets

# ======== original cell 15 [markdown] ========
# 📌 **Plotting a sample grid** of the data. We see that there is a large variability in sea turtles, which were taken underwater in their natural habitat. On the other hands, the images of lizards were taken in captivity.

# ======== original cell 16 [code] ========
for dataset in datasets.values():
    dataset.plot_grid(n_rows=3, n_cols=4, rotate=False);

# ======== original cell 17 [markdown] ========
# ## Inference with MegaDescriptor and MiewID
# 
# Instead of training a classifier, we can just use out of the shelf pretrained models - [MegaDescriptor](https://huggingface.co/BVRA/MegaDescriptor-L-384) and [MiewID](https://huggingface.co/conservationxlabs/miewid-msv3). We use MegaDescriptor to extract features from sea turtles and MiewID for lizards and then cosine similarity to compute the similarity for each pair of images. Since the cosine similarity reflects the angle between the feature vectors, high similarity means that the feature vectors are close to each other and should depict the same individual.
# 
# **Note:** It is highly recommended to use the GPU acceleration.

# ======== original cell 18 [code] ========
device = 'cuda'
batch_size = 32

similarities = {}
for name, dataset in datasets.items():
    # Select the model for feature extraction
    if name in ['SalamanderID2025', 'SeaTurtleID2022']:
        model = timm.create_model("hf-hub:BVRA/MegaDescriptor-L-384", pretrained=True).eval()
        size = 384
    elif name in ['LynxID2025', 'TexasHornedLizards']:
        model = AutoModel.from_pretrained('conservationxlabs/miewid-msv3',trust_remote_code=True, low_cpu_mem_usage=False, device_map=None, )
        size = 512
    else:
        raise ValueError('Name does not exist')

    # Set the extractor and transform for the images
    matcher = CosineSimilarity()
    extractor = DeepFeatures(model=model, device=device, batch_size=batch_size)
    transform = T.Compose([
        T.Resize(size=(size, size)),
        T.ToTensor(),
        T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

    # Set the transform for images
    dataset.set_transform(transform)
    # Extract features
    features = extractor(dataset)
    # Compute the similarity matrix
    similarity = matcher(features, features)
    similarities[name] = similarity

# ======== original cell 19 [markdown] ========
# The next cell shows that TexasHornedLizards has 274 images. Each of the image has a feature vector of size 2152. The similarity matrix computes the similarity between each pair of images and therefore, it is symmetric and of size (274, 274).

# ======== original cell 20 [code] ========
print(f'Dataset {name} with {len(dataset)} images.')
print(f'Features have size {features.features.shape}.')
print(f'Similarity matrix has shape {similarity.shape}.')

# ======== original cell 21 [markdown] ========
# We intend to use the clustering algorithm DBSCAN on the similarity matrix. Since this algoritm return -1 for unclustered entries, we write a function `relabel_negatives`, which creates new clusters for these clusters (each new cluster with one element). For DBSCAN, we specify `min_samples=2` to allow for small clusters and select the epsilon parameters (determining the radius of the clusters) rather arbitrarily. Also due to DBSCAN requirements, we need to convert the similarity matrix into the distance matrix.

# ======== original cell 22 [code] ========
def relabel_negatives(labels):
    labels = np.array(labels)
    neg_indices = np.where(labels == -1)[0]
    new_labels = np.arange(labels.max()+1, labels.max()+1+len(neg_indices))
    labels[neg_indices] = new_labels
    return labels

def run_DBSCAN(similarity, eps):
    # Convert similarity (high is good) to distance (small is good)
    distance = (np.max(similarity) - np.maximum(similarity, 0)) / np.max(similarity)
    # Obtain predictions
    clustering = DBSCAN(eps=eps, metric='precomputed', min_samples=2)
    clusters = clustering.fit(distance)
    # Relabel -1 clusters into separate clusters
    return relabel_negatives(clusters.labels_)

# ======== original cell 23 [markdown] ========
# Now we run DBSCAN for all extracted similarity matrices and save the results. We select the parameter eps rather arbitrarily.

# ======== original cell 24 [code] ========
results = None
eps_opt = {
    'LynxID2025': 0.3,
    'SalamanderID2025': 0.2,
    'SeaTurtleID2022': 0.4,
    'TexasHornedLizards': 0.24,
}
for name, similarity in similarities.items():
    # Save the clusters for one dataset
    clusters = run_DBSCAN(similarity, eps_opt[name])
    result = pd.DataFrame({
        'image_id': datasets[name].metadata['image_id'],
        'cluster': [f'cluster_{name}_{c}' for c in clusters]
    })
    # Merge the clusters to other datasets
    results = pd.concat((results, result))
results.to_csv('submission.csv', index=False)

# ======== original cell 25 [markdown] ========
# ## Visualizing parameter eps
# 
# We can run DBSCAN for multiple values or eps and visualize the number of clusters. Small eps correspond to 274 clusters (each cluster is one images) and large eps to 1 cluster (all images are in one cluster)

# ======== original cell 26 [code] ========
eps_all = np.linspace(0.00001, 1, 500)
n_clusters = []
for eps in eps_all:
    clusters = run_DBSCAN(similarity, eps)
    n_clusters.append(len(np.unique(clusters)))

plt.plot(eps_all, n_clusters)
plt.vlines(eps_opt[name], min(n_clusters), max(n_clusters), linestyles='dotted')
plt.title('number of clusters')
plt.xlabel('eps (minimum cluster distance for DBSCAN)');

# ======== original cell 27 [markdown] ========
# We can also inspect the images manually. Plotting the clusters shows that most of the clusters are correct (but ofr example  the last plotted cluster is wrong).

# ======== original cell 28 [code] ========
clusters = run_DBSCAN(similarity, eps_opt[name])
n_plot = 5
i_plot = pd.Series(clusters).value_counts().index
for i in i_plot[:n_plot]:
    dataset.plot_grid(idx = clusters == i, n_cols=3, img_min=500, rotate=False)
