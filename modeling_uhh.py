# Import the required libraries and modules
import numpy as np
from scipy.signal import medfilt
from scipy.interpolate import griddata

if __name__ == "__main__":

    # Reading datasets
    ori_data = np.loadtxt('model_orien_outputs.txt')

    # Separating data
    ori_pot  = ori_data[:, 3].reshape((250, 250))
    ori_gz   = ori_data[:, 4].reshape((250, 250))
    ori_gxx  = ori_data[:, 5].reshape((250, 250))
    ori_gyy  = ori_data[:, 6].reshape((250, 250))
    ori_gxy  = ori_data[:, 7].reshape((250, 250))

    # Data processing
    # interpolation processing
    lons = np.linspace(-120, -70, 250)
    lats = np.linspace(-45, 5, 250)
    Lons, Lats = np.meshgrid(lons, lats)

    lons_interp = np.linspace(-120, -70, 1001)
    lats_interp = np.linspace(-45, 5, 1001)
    Lons_interp, Lats_interp = np.meshgrid(lons_interp, lats_interp)

    pot_interp =  griddata((Lons.ravel(), Lats.ravel()), ori_pot.ravel(), (Lons_interp, Lats_interp), method='cubic')
    gz_interp =  griddata((Lons.ravel(), Lats.ravel()), ori_gz.ravel(), (Lons_interp, Lats_interp), method='cubic')
    gxx_interp =  griddata((Lons.ravel(), Lats.ravel()), ori_gxx.ravel(), (Lons_interp, Lats_interp), method='cubic')
    gyy_interp =  griddata((Lons.ravel(), Lats.ravel()), ori_gyy.ravel(), (Lons_interp, Lats_interp), method='cubic')
    gxy_interp =  griddata((Lons.ravel(), Lats.ravel()), ori_gxy.ravel(), (Lons_interp, Lats_interp), method='cubic')

    # Median filtering; window size: 11*11
    pot_filt = medfilt(pot_interp, kernel_size = 11)
    gz_filt = medfilt(gz_interp, kernel_size = 11)
    gxx_filt = medfilt(gxx_interp, kernel_size = 11)
    gyy_filt = medfilt(gyy_interp, kernel_size = 11)
    gxy_filt = medfilt(gxy_interp, kernel_size = 11)

    # Calculate the horizontal gradient
    Uhh_filt = 0.5*(gxx_filt + gyy_filt + np.sqrt((gxx_filt - gyy_filt)**2 + 4*gxy_filt*gxy_filt))  # ref. Supporting Information eq.S11

    # Data flipping
    gz_flip = np.flipud(gz_filt)
    Uhh_flip = np.flipud(Uhh_filt)

    # Save data
    np.save('gz_modeled.npy', gz_flip)
    np.save('Uhh_modeled.npy', Uhh_flip)