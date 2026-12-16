# Student Exercise — KNN and K-Means

## What I Did
Used KNN to classify Iris flowers, and K-Means to discover groups in unlabeled data.

## Datasets

### 1. Iris Dataset (for KNN)
- 150 flowers, 4 features
- Features: sepal length, sepal width, petal length, petal width (cm)
- Target: 3 flower types - setosa (0), versicolor (1), virginica (2)
- Source: `load_iris()` from sklearn

### 2. Blobs Dataset (for K-Means)
- 400 dots, 2 features
- 4 hidden groups, created with `make_blobs(n_samples=400, centers=4)`
- No labels used for training - unsupervised

## Exercise 1 - Load and Inspect Iris
- Loaded Iris with `load_iris(as_frame=True)`
- Shape: (150, 4)
- Class names: setosa, versicolor, virginica

## Exercise 2 - Train / Test Split
- Split with `test_size=0.25, random_state=42, stratify=y`
- Train: 112 flowers, Test: 38 flowers
- Used `stratify=y` to keep the same mix of flower types in train and test

## Exercise 3 - Train a KNN Classifier
- Pipeline: `StandardScaler` + `KNeighborsClassifier(n_neighbors=5)`
- KNN = look at 5 nearest neighbours and copy the majority
- Scaler = make all measurements fair, so big numbers don't dominate
- **Accuracy with k=5: 0.921 (35/38 correct)**
- Only mistake: 3 virginica predicted as versicolor

## Exercise 4 - Try Different k
- Tested k = 1 to 30, plotted k vs accuracy
- **Best k: 9 (also 10-18 tie) - Accuracy: 0.974 (37/38 correct)**
- Reflection:
    - Very small k (k=1) = 94.7%, unstable because it copies only 1 neighbour
    - Very large k (k=30) = 86.8%, too general, can't see borders between classes

## Exercise 5 - K-Means Clustering
- Fit `KMeans(n_clusters=4)` on blobs data
- Plotted dots colored by cluster, with centers as red X
- K-Means = pick 4 centers, assign each dot to closest center, move center, repeat

## Exercise 6 - Choose k for K-Means
- Tested k = 2 to 8
- Inertia (lower = tighter) and Silhouette (higher = better separated)
- Results:
    - k=2: silhouette 0.586
    - k=3: silhouette 0.747
    - k=4: silhouette 0.773 - BEST
    - k=5: silhouette 0.680
    - k=8: silhouette 0.335
- **Chose k=4** - elbow bends at 4 and silhouette peaks at 4. Both methods agreed.

## Final Answers
1. **Best k for K-Means:** 4
2. **Did elbow and silhouette agree?** Yes, both point to 4
3. **K-Means vs KNN:** KNN is supervised (has labels, predicts), K-Means is unsupervised (no labels, discovers groups). KNN's k = number of neighbours, K-Means' k = number of clusters.

## What I Learned
- KNN copies neighbours, K-Means finds groups
- Scaling matters for distance-based models
- Small k = flexible but noisy, Large k = stable but too smooth
- Elbow + Silhouette together help choose k for clustering

## How to Run
```bash
pip install pandas scikit-learn matplotlib
jupyter notebook
