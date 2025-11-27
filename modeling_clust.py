import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from scipy.signal import medfilt
from sklearn.preprocessing import RobustScaler
from sklearn.preprocessing import PowerTransformer

if __name__ == "__main__":

    # data loading
    SRF_modeled = np.load('SRF_modeled.npy')
    Uhh_modeled = np.load('Uhh_modeled.npy')

    # Yeo-Johnson Eliminate the skewed distribution of data
    SRF_flat = SRF_modeled.reshape(-1, 1)
    Uhh_flat = Uhh_modeled.reshape(-1, 1)

    combined_data1 = np.hstack([SRF_flat, Uhh_flat])
    pt = PowerTransformer(method='yeo-johnson', standardize=True)
    pt.fit(combined_data1)
    combined_trans = pt.transform(combined_data1)

    SRF_trans = combined_trans[:, 0].reshape(-1, 1)
    Uhh_trans = combined_trans[:, 1].reshape(-1, 1)

    # Robust normalization
    combined_data2 = np.hstack([SRF_trans, Uhh_trans])
    scaler = RobustScaler()
    combined_scaled = scaler.fit_transform(combined_data2)
    SRF_scaled = combined_scaled[:, 0]
    Uhh_scaled = combined_scaled[:, 1]

    # Create training dataset
    Training_data = np.vstack((SRF_scaled.ravel(), Uhh_scaled.ravel())).T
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