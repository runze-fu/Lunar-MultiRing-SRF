import numpy as np
import pyshtools as pysh
from scipy.interpolate import griddata

def topographic_data_computing(extent, degrees, interpolation = 'True'):
    """
    Calculate the topographic data of a certain area from the global spherical harmonic coefficients
    Input:
        extent:  [west, east, south, north]
        degrees: [lmin, lmax]
        interpolation: 'True' or 'None'; Whether to interpolate it into a 1001*1001 grid
    Output:
        topo_data: Computed topographic data
    """
    # Parameters
    ref_radius = 1738.0e3
    [west, east, south, north] = extent
    [dmin, dmax] = degrees

    # Calculate topographic data
    shape_coef = pysh.datasets.Moon.LDEM_shape_pa(lmax = dmax)    # topographic data
    shape_grid = shape_coef.expand(grid = 'DH2') 
    topo_grid = (shape_grid - ref_radius) / 1e3

    # Obtain the data of the research area
    # ！！！ Errors may occur in areas spanning the meridian
    pixel_lon = 360 / (topo_grid.data.shape[1] - 1)
    pixel_lat = 180 / (topo_grid.data.shape[0] - 1)

    min_lon_index = round((360 + west) / pixel_lon + 1)
    max_lon_index = round((360 + east) / pixel_lon + 1)
    min_lat_index = round((90 - south) / pixel_lat + 1)
    max_lat_index = round((90 - north) / pixel_lat + 1)

    ini_data = topo_grid.data[max_lat_index : min_lat_index + 1, 
                              min_lon_index : max_lon_index + 1]    
    
    if interpolation == 'True':
        # interpolation processing
        lons = np.linspace(west, east, ini_data.shape[1])
        lats = np.linspace(south, north, ini_data.shape[0])
        Lons, Lats = np.meshgrid(lons, lats)

        lons_interp = np.linspace(west, east, 1001)
        lats_interp = np.linspace(south, north, 1001)
        Lons_interp, Lats_interp = np.meshgrid(lons_interp, lats_interp)

        topo_data =  griddata((Lons.ravel(), Lats.ravel()), ini_data.ravel(), (Lons_interp, Lats_interp), method='cubic')
    elif interpolation == 'None':
        topo_data = ini_data
    else:
        raise TypeError("interpolation should be: 'True' or 'None'")
    
    return topo_data

if __name__ == "__main__":

    # Compute topographic data
    topo_data = topographic_data_computing(extent = [-120, -70, -45, 5], degrees = [0, 2879])

    # Save data
    np.save("topo_data.npy", topo_data)