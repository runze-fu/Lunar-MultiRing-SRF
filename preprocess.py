import numpy as np
from scipy.signal import medfilt
from sklearn.preprocessing import RobustScaler
from sklearn.preprocessing import PowerTransformer


if __name__ == "__main__":

    # data loading
    SRF_data = np.load('SRF_data.npy')
    Uhh_data = np.load('Uhh_data.npy')

    # Outliers beyond 99% are excluded
    SRF_cleaned = np.clip(SRF_data, np.percentile(SRF_data, 1), np.percentile(SRF_data, 99))
    Uhh_cleaned = np.clip(Uhh_data, np.percentile(Uhh_data, 1), np.percentile(Uhh_data, 99))

    # Median filtering; The window size is 11*11
    SRF_filtered = medfilt(SRF_cleaned, kernel_size = 11)
    Uhh_filtered = medfilt(Uhh_cleaned, kernel_size = 11)

    # Yeo-Johnson Eliminate the skewed distribution of data
    SRF_flat = SRF_filtered.reshape(-1, 1)
    Uhh_flat = Uhh_filtered.reshape(-1, 1)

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

    # Features extraction
    c = 1.5
    median_value = np.median(SRF_scaled)
    mad = np.median(np.abs(SRF_scaled - median_value))
    lower_bound = median_value - c * mad
    upper_bound = median_value + c * mad
    Features = np.where((SRF_scaled > upper_bound) | (SRF_scaled < lower_bound), SRF_scaled, 0)

    SRF_prepared = Features.reshape(1001, 1001)
    Uhh_prepared = Uhh_scaled.reshape(1001, 1001)

    # Save data
    np.save("SRF_prepared.npy", SRF_prepared)
    np.save("Uhh_prepared.npy", Uhh_prepared)