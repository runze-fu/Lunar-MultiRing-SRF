import numpy as np
import utils as ut
import pyshtools as pysh
from scipy.interpolate import griddata

def uhh_data_computing(extent, degrees, interpolation = 'True'):
    """
    Calculate the Uhh data of a certain area from the global spherical harmonic coefficients
    Input:
        extent:  [west, east, south, north]
        degrees: [lmin, lmax]
        interpolation: 'True' or 'None'; Whether to interpolate it into a 1001*1001 grid
    Output:
        Uhh_data: Computed Uhh data
    """
    # Parameters
    ref_radius = 1738.0e3
    [west, east, south, north] = extent
    [dmin, dmax] = degrees

    # Calculate Uhh data
    shape_coef = pysh.datasets.Moon.LDEM_shape_pa(lmax = dmax)  # topographic spherical harmonic coefficients
    grav_coef = pysh.datasets.Moon.GRGM1200B_RM1_1E0(lmax = dmax)  # Gravitational spherical harmonic coefficients

    # Topographic correction
    tc_coef = pysh.SHGravCoeffs.from_shape(shape_coef, rho = 2550, gm = grav_coef.gm)  # Topographic correction equivalent coefficients
    tc_coef = tc_coef.change_ref(r0 = ref_radius)
    boug_coef = grav_coef - tc_coef

    # Spherical harmonic coefficient filtering
    boug_coef_filt = ut.coef_filter(boug_coef, lmin = dmin, lmax = dmax)

    # Calculate tensor and Uhh
    GGT = boug_coef_filt.tensor()
    GGT.compute_eigh()

    # Obtain the data of the research area
    # ！！！ Errors may occur in areas spanning the meridian
    pixel_lon = 360 / (GGT.eighh.data.shape[1] - 1)
    pixel_lat = 180 / (GGT.eighh.data.shape[0] - 1)

    min_lon_index = round((360 + west) / pixel_lon + 1)
    max_lon_index = round((360 + east) / pixel_lon + 1)
    min_lat_index = round((90 - south) / pixel_lat + 1)
    max_lat_index = round((90 - north) / pixel_lat + 1)

    ini_data = GGT.eighh.data[max_lat_index : min_lat_index + 1, 
                              min_lon_index : max_lon_index + 1]
    
    if interpolation == 'True':
        # interpolation processing
        lons = np.linspace(west, east, ini_data.shape[1])
        lats = np.linspace(south, north, ini_data.shape[0])
        Lons, Lats = np.meshgrid(lons, lats)

        lons_interp = np.linspace(west, east, 1001)
        lats_interp = np.linspace(south, north, 1001)
        Lons_interp, Lats_interp = np.meshgrid(lons_interp, lats_interp)

        Uhh_data =  griddata((Lons.ravel(), Lats.ravel()), ini_data.ravel(), (Lons_interp, Lats_interp), method='cubic')
    elif interpolation == 'None':
        Uhh_data = ini_data
    else:
        raise TypeError("interpolation should be: 'True' or 'None'")
    
    return Uhh_data

if __name__ == "__main__":

    # Compute Uhh data
    Uhh_data = uhh_data_computing(extent = [-120, -70, -45, 5], degrees = [50, 350])
    # Save data
    np.save("Uhh_data.npy", Uhh_data)