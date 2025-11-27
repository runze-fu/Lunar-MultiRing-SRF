# Import the required libraries and modules
import numpy as np
import utils as ut
from scipy.signal import medfilt
from scipy.interpolate import griddata

if __name__ == "__main__":

    # Constants
    r_0 = 1738e3

    # Reading datasets
    polar_data = np.loadtxt('model_polar_outputs.txt')

    # Separating data
    polar_pot  = polar_data[:, 3].reshape((70, 720))
    polar_gz   = polar_data[:, 4].reshape((70, 720))
    polar_gxx  = polar_data[:, 5].reshape((70, 720))
    polar_gyy  = polar_data[:, 6].reshape((70, 720))
    polar_gxy  = polar_data[:, 7].reshape((70, 720))

    # Calculate the rotational coordinates of the area with (-95, -20) as the center point
    lams_polar = np.linspace(-180, 180, 720)
    phis_polar = np.linspace(50, 85, 70)
    Lams_polar, Phis_polar = np.meshgrid(lams_polar, phis_polar)

    Lams_polar_flat = Lams_polar.reshape(-1)
    Phis_polar_flat = Phis_polar.reshape(-1)
    Rs_polar_flat = 1e3 * np.ones(Phis_polar_flat.shape) + r_0

    Coords_polar_matrix = np.vstack((Lams_polar_flat, Phis_polar_flat, Rs_polar_flat))

    # ref.Supporting Information eq.S15,eq.S16
    Coords_rotate_matrix = ut.rotate_spherical_coords(Coords_polar_matrix, rotate_angle=[-95, 110], rotate_type='yz', max_radius=r_0+1e3) 
    Lams_rotate_flat = Coords_rotate_matrix[0, :]
    Phis_rotate_flat = Coords_rotate_matrix[1, :]

    # interpolation processing
    lams = np.linspace(-120, -70, 1001)
    phis = np.linspace(-45, 5, 1001)
    Lams, Phis = np.meshgrid(lams, phis)

    rot_gxx = griddata((Lams_rotate_flat, Phis_rotate_flat), polar_gxx.ravel(), 
                        (Lams.ravel(), Phis.ravel()), method='nearest')
    rot_gyy = griddata((Lams_rotate_flat, Phis_rotate_flat), polar_gyy.ravel(), 
                        (Lams.ravel(), Phis.ravel()), method='nearest')

    rot_gxx = rot_gxx.reshape(1001, 1001)
    rot_gyy = rot_gyy.reshape(1001, 1001)

    # Median filtering; window size: 11*11
    rot_gxx_filt = medfilt(rot_gxx, kernel_size = 11)
    rot_gyy_filt = medfilt(rot_gyy, kernel_size = 11)

    # Calculate the horizontal gradient
    SRF_modeled = np.abs(rot_gxx_filt) - np.abs(rot_gyy_filt)

    # Data flipping
    SRF_modeled = np.flipud(SRF_modeled)

    # Save data
    np.save('SRF_modeled.npy', SRF_modeled)