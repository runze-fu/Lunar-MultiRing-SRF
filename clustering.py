import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans


if __name__ == "__main__":

    # data loading
    SRF_prepared = np.load('SRF_prepared.npy')
    Uhh_prepared = np.load('Uhh_prepared.npy')

    # Create training dataset
    Training_data = np.vstack((SRF_prepared.ravel(), Uhh_prepared.ravel())).T
    print('training dataset size:',Training_data.shape)

    # K-means clustering analysis
    kmeans = KMeans(n_clusters = 6, init = 'k-means++', n_init = 50, 
                    max_iter = 500, tol = 1e-6, random_state = 42, algorithm = 'lloyd')
    kmeans.fit(Training_data)

    centroids = kmeans.cluster_centers_
    print('centroids:', centroids)

    labels = kmeans.labels_.reshape((1001, 1001))

    # Reset labels
    labels_flat = labels.flatten()
    labels_flat = labels_flat + 6

    i = 0
    for v in labels_flat:
        if v == 6:
            labels_flat[i] = 2
        elif v == 7:
            labels_flat[i] = 0
        elif v == 8:
            labels_flat[i] = 3
        elif v == 9:
            labels_flat[i] = 5
        elif v == 10:
            labels_flat[i] = 4
        elif v == 11:
            labels_flat[i] = 1
        i = i + 1

    labels_norm = labels_flat.reshape(1001, 1001)

    np.save('labels_norm.npy', labels_norm)