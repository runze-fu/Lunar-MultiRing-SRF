import numpy as np
import utils as ut
import pyshtools as pysh
from scipy.interpolate import griddata

def srf_data_computing(extent, center, degrees, interpolation = 'True'):
    """
    Calculate the srf data of a certain area from the global spherical harmonic coefficients
    Input:
        extent:  [west, east, south, north]
        center:  [clon, clat]   the center of the region
        degrees: [lmin, lmax]
        interpolation: 'True' or 'None'; Whether to interpolate it into a 1001*1001 grid
    Output:
        SRF_data: Computed SRF data
    """
    # Parameters
    ref_radius = 1738.0e3
    [west, east, south, north] = extent
    [clon, clat] = center
    [dmin, dmax] = degrees

    # Initialize the rotation angles
    alpha, beta, gamma = 0, 0, 0
    if clon >= 0:
        alpha = clon
    else:
        alpha = 360 + clon   
    beta = 90 - clat

    # Computing SRF data
    shape_coef = pysh.datasets.Moon.LDEM_shape_pa(lmax = dmax)  # topographic spherical harmonic coefficients
    grav_coef = pysh.datasets.Moon.GRGM1200B_RM1_1E0(lmax = dmax)  # Gravitational spherical harmonic coefficients

    # Topographic correction
    tc_coef = pysh.SHGravCoeffs.from_shape(shape_coef, rho = 2550, gm = grav_coef.gm)  # Topographic correction equivalent coefficients
    tc_coef = tc_coef.change_ref(r0 = ref_radius)
    boug_coef = grav_coef - tc_coef

    # Spherical harmonic coefficient filtering
    boug_coef_filt = ut.coef_filter(boug_coef, lmin = dmin, lmax = dmax)

    # Rotate the coordinate system to set the center of the study area as the North Pole    
    boug_coef_filt_rot = boug_coef_filt.rotate(alpha, beta, gamma)

    # Computing rotated tensor and SRF
    GGT_filt_rot = boug_coef_filt_rot.tensor()
    SRF_rot = GGT_filt_rot.vxx.copy()  # Initialize SRF as a class of pysh
    SRF_rot.data = np.abs(GGT_filt_rot.vxx.data) - np.abs(GGT_filt_rot.vyy.data)  # Computing SRF
    SRF_coef_rot = SRF_rot.expand()  # restore the SRF to the form of coefficients

    # Rotate the coordinate system to point to the original North Pole
    SRF_coef = SRF_coef_rot.rotate(-gamma, -beta, -alpha)
    SRF_grid = SRF_coef.expand()   # global SRF data

    # Obtain the data of the research area
    # ！！！ Errors may occur in areas spanning the meridian
    pixel_lon = 360 / (SRF_grid.data.shape[1] - 1)
    pixel_lat = 180 / (SRF_grid.data.shape[0] - 1)

    min_lon_index = round((360 + west) / pixel_lon + 1)
    max_lon_index = round((360 + east) / pixel_lon + 1)
    min_lat_index = round((90 - south) / pixel_lat + 1)
    max_lat_index = round((90 - north) / pixel_lat + 1)

    ini_data = SRF_grid.data[max_lat_index : min_lat_index + 1,
                             min_lon_index : max_lon_index + 1]
    
    if interpolation == 'True':
        # interpolation processing
        lons = np.linspace(west, east, ini_data.shape[1])
        lats = np.linspace(south, north, ini_data.shape[0])
        Lons, Lats = np.meshgrid(lons, lats)

        lons_interp = np.linspace(west, east, 1001)
        lats_interp = np.linspace(south, north, 1001)
        Lons_interp, Lats_interp = np.meshgrid(lons_interp, lats_interp)

        SRF_data =  griddata((Lons.ravel(), Lats.ravel()), ini_data.ravel(), (Lons_interp, Lats_interp), method='cubic')
    elif interpolation == 'None':
        SRF_data = ini_data
    else:
        raise TypeError("interpolation should be: 'True' or 'None'")
    
    return SRF_data

if __name__ == "__main__":

    # Compute SRF data
    SRF_data = srf_data_computing(extent = [-120, -70, -45, 5], center = [-94.8, -20.1], degrees = [50, 350])  # ref. Neumann et al. (2015)
    # Save data
    np.save("SRF_data.npy", SRF_data)