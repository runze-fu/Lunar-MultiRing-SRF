# Import the required libraries and modules
import numpy as np

# Constants
r_0 = 1738e3     #  The reference radius of Moon
r_e = 6378e3    #  The reference radius of Earth 
delta_r = r_e - r_0  # The default reference radius of the Tesseroids software is the Earth radius

def coordinates_sphere2cartesian(lam_deg, phi_deg, r):
    """
    Convert spherical coordinates to Cartesian coordinates
    Inputs:
        lam_deg: [int/float]; Longitude (in degrees)
        phi_deg: [int/float]; Latitude (in degrees)
        r: [int/float]; Geocentric distance
    Outputs:
        np.array([x, y, z]): Cartesian coordinates
    """
    # Convert degrees to radians
    lam_rad = np.deg2rad(lam_deg)
    phi_rad = np.deg2rad(phi_deg)

    # coordinate transformation   ref. Supporting Information eq.S12
    x = r * np.cos(phi_rad) * np.cos(lam_rad)
    y = r * np.cos(phi_rad) * np.sin(lam_rad)
    z = r * np.sin(phi_rad)

    return np.array([x, y, z])

def gridding_tesseroids(region_size, tess_nums):
    """
    Disperse the research area into tesseroids
    Inputs:
        region_size: [lam_min, lam_max, phi_min, phi_max, r_max, r_min]; The total size of the study area
        tess_nums: [nlam, nphi, nr]; Number of tesseroids
    Outputs:
        gridding_tess: numpy.array(N*6); A list of discreted tesseroids
    """
    # Set the area size
    lam_min, lam_max, phi_min, phi_max, r_max, r_min = region_size
    nlam, nphi, nr = tess_nums

    # Standard numerical type
    dtype = np.float32

    # Calculate the grid points (boundaries)
    lam_edges = np.linspace(lam_min, lam_max, nlam+1, dtype = dtype)
    phi_edges = np.linspace(phi_min, phi_max, nphi+1, dtype = dtype)
    r_edges = np.linspace(r_min, r_max, nr+1, dtype = dtype)

    # The six boundaries of each unit: west/east/south/north/bottom/top
    lam_w = lam_edges[:-1]  # west boundary
    lam_e = lam_edges[1:]   # east boundary
    phi_s = phi_edges[:-1]  # south boundary
    phi_n = phi_edges[1:]   # north boundary
    r_lower = r_edges[:-1]  # Lower boundary (deeper values, more negative values)
    r_upper = r_edges[1:]   # Upper boundary (shallower value)

    # Index order (Quick expand order) : lon (i) -> lat (j) -> depth (k)
    num_cells = int(nlam) * int(nphi) * int(nr)
    print(f"The total number of units to be generated: {num_cells:,}")

    # Create an array of boundaries after repetition/tiling
    # lon direction: Repeat ny*nz times for each lon unit
    lam_w_rep = np.repeat(lam_w, nphi * nr)
    lam_e_rep = np.repeat(lam_e, nphi * nr)

    # lat direction: First, repeat nz times for each lat unit (corresponding to the depth layer), and then lay out all lon units
    phi_s_rep = np.tile(np.repeat(phi_s, nr), nlam)
    phi_n_rep = np.tile(np.repeat(phi_n, nr), nlam)

    # depth direction: Spread the depth vector across the entire grid of longitude and latitude
    r_lower_rep = np.tile(r_lower, nlam * nphi)
    r_upper_rep = np.tile(r_upper, nlam * nphi)

    # Check the consistency of length
    assert lam_w_rep.shape[0] == num_cells
    assert phi_s_rep.shape[0] == num_cells
    assert r_lower_rep.shape[0] == num_cells

    gridding_tess = np.column_stack((lam_w_rep, lam_e_rep, phi_s_rep, phi_n_rep, r_upper_rep, r_lower_rep)).astype(dtype)

    print("The shape of gridding_tess:", gridding_tess.shape)
    print("The dtype of gridding_tess:", gridding_tess.dtype)

    return gridding_tess

def find_polar_ring_stru(gridding_tess, radius_inner, radius_outer, top, bottom, density):
    """
    Search for the tesseroids that conform to the ring structures in the tesseroids list of the polar region
    Inputs:
        gridding_tess: numpy.array(N*6); tesseroids list
        radius_inner: int/float; The internal radius of the ring structures
        radius_outer: int/float; The external radius of the ring structures
        top: int/float; The top depth of the ring structures
        bottom: int/float; The bottom depth of the ring structures
        density: int/float; The density of the ring structures
    Outputs:
        ring_tess: A list of tesseroids conforming to a ring structure
    """
    # Lunar reference radius
    r0 = 1738e3  # unit: m

    # Calculate the longitude, latitude and depth of the center of the calculation unit
    phi_tess = 0.5 * (gridding_tess[:, 2] + gridding_tess[:, 3])
    r_tess = 0.5 * (gridding_tess[:, 4] + gridding_tess[:, 5])
    theta_tess = 90 - phi_tess

    # Convert latitude to radians
    theta_tess_rad = np.deg2rad(theta_tess)
    dis = r0 * theta_tess_rad

    # Generate a mask and assign a value to the area
    mask_ring = (dis >= radius_inner) & (dis <= radius_outer) & (r_tess >= bottom) & (r_tess <= top)
    ring_coords = gridding_tess[mask_ring]

    density_ring = density * np.ones((ring_coords.shape[0], 1))
    ring_tess = np.hstack((ring_coords, density_ring))

    print(f"The number of eligible units: {ring_tess.shape[0]}")

    return ring_tess

def find_polar_radial_stru(gridding_tess, azimuth_low, azimuth_high, 
                           radius_inner, radius_outer, top, bottom, density):
    """
    Search for the tesseroids that conform to the radial structures in the tesseroids list of the polar region
    Inputs:
        gridding_tess: numpy.array(N*6); tesseroids list
        azimuth_low: int/float; The lower azimuth of the radial structure
        azimuth_high: int/float; The higher azimuth of the radial structure
        radius_inner: int/float; The internal radius of the radial structures
        radius_outer: int/float; The external radius of the radial structures
        top: int/float; The top depth of the radial structures
        bottom: int/float; The bottom depth of the radial structures
        density: int/float; The density of the radial structures
    Outputs:
        radial_tess: A list of tesseroids conforming to a radial structure
    """
    # Lunar reference radius
    r0 = 1738e3  # unit: m

    # Calculate the longitude, latitude and depth of the center of the calculation unit
    lam_tess = 0.5 * (gridding_tess[:, 0] + gridding_tess[:, 1])
    phi_tess = 0.5 * (gridding_tess[:, 2] + gridding_tess[:, 3])
    r_tess = 0.5 * (gridding_tess[:, 4] + gridding_tess[:, 5])
    theta_tess = 90 - phi_tess

    # Convert longitude and latitude to radians
    lam_tess_rad = np.deg2rad(lam_tess)
    theta_tess_rad = np.deg2rad(theta_tess)

    # Calculate distance
    dis = r0 * theta_tess_rad

    # Make Mask
    az_mask = (lam_tess >= azimuth_low) & (lam_tess <= azimuth_high)
    radial_mask = (dis >= radius_inner) & (dis <= radius_outer)
    r_mask = (r_tess >= bottom) & (r_tess <= top)
    
    # Generate a mask and assign a value to the area
    mask_radial = az_mask & radial_mask & r_mask
    radial_coords = gridding_tess[mask_radial]

    density_radial = density * np.ones((radial_coords.shape[0], 1))
    radial_tess = np.hstack((radial_coords, density_radial))

    print(f"The number of eligible units: {radial_tess.shape[0]}")

    return radial_tess

def find_ring_structures(gridding_tess, center, radius_inner, radius_outer, top, bottom, density):
    """
    Search for the tesseroids that conform to the ring structures in the tesseroids list
    Inputs:
        gridding_tess: numpy.array(N*6); tesseroids list
        center: [lam0, phi0]; The center point of the ring structure
        radius_inner: int/float; The internal radius of the ring structures
        radius_outer: int/float; The external radius of the ring structures
        top: int/float; The top depth of the ring structures
        bottom: int/float; The bottom depth of the ring structures
        density: int/float; The density of the ring structures
    Outputs:
        ring_tess: A list of tesseroids conforming to a ring structure
    """
    # Lunar reference radius
    r0 = 1738e3  # unit: m

    # Calculate the longitude, latitude and depth of the center of the calculation unit
    lam0, phi0 = center
    lam_tess = 0.5 * (gridding_tess[:, 0] + gridding_tess[:, 1])
    phi_tess = 0.5 * (gridding_tess[:, 2] + gridding_tess[:, 3])
    r_tess = 0.5 * (gridding_tess[:, 4] + gridding_tess[:, 5])

    # Convert longitude and latitude to radians
    lam_tess_rad = np.deg2rad(lam_tess)
    phi_tess_rad = np.deg2rad(phi_tess)
    lam0_rad = np.deg2rad(lam0)
    phi0_rad = np.deg2rad(phi0)

    # Calculate the arc length (unit: m) using the spherical cosine formula and generate the longitude and latitude filtering mask
    cos_dis = np.sin(phi0_rad) * np.sin(phi_tess_rad) + np.cos(phi0_rad) * np.cos(phi_tess_rad) * np.cos(lam_tess_rad - lam0_rad)
    cos_dis = np.clip(cos_dis, -1.0, 1.0)
    dis  = r0 * np.arccos(cos_dis)

    # Generate a mask and assign a value to the area
    mask_ring = (dis >= radius_inner) & (dis <= radius_outer) & (r_tess >= bottom) & (r_tess <= top)
    Ring_coords = gridding_tess[mask_ring]

    density_ring = density * np.ones((Ring_coords.shape[0], 1))
    ring_tess = np.hstack((Ring_coords, density_ring))

    print(f"The number of eligible units: {ring_tess.shape[0]}")

    return ring_tess

def find_linear_structures(gridding_tess, point_a, point_b, width, density):
    """
    Search for the tesseroids that conform to the linear structures in the tesseroids list
    Inputs:
        gridding_tess: numpy.array(N*6); tesseroids list
        point_a: [lam, phi, r]; The endpoint a of the linear structure
        point_b: [lam, phi, r]; The endpoint b of the linear structure
        width: int/float; The width of the linear structure
        density: int/float; The density of the linear structure
    Outputs:
        linear_tess: A list of tesseroids conforming to a linear structure
    """
    # Calculate the longitude, latitude and depth of the center of the tesseroids
    lam_tess = 0.5 * (gridding_tess[:, 0] + gridding_tess[:, 1])
    phi_tess = 0.5 * (gridding_tess[:, 2] + gridding_tess[:, 3])
    r_tess = 0.5 * (gridding_tess[:, 4] + gridding_tess[:, 5])

    # Convert the endpoints to Cartesian coordinates
    Pa_cart = coordinates_sphere2cartesian(point_a[0], point_a[1], point_a[2])
    Pb_cart = coordinates_sphere2cartesian(point_b[0], point_b[1], point_b[2])

    # Convert the centers of tesseroids to Cartesian coordinates 
    # (this can be calculated block by block or converted all at once)
    num_tesseroids = gridding_tess.shape[0]
    chunk = 50000
    mask_linear = np.zeros(num_tesseroids, dtype=bool)
    print("Start calculating...")
    for start in range(0, num_tesseroids, chunk):
        
        end = min(start + chunk, num_tesseroids)
        lam_chunk = lam_tess[start:end]
        phi_chunk = phi_tess[start:end]
        r_chunk = r_tess[start:end]

        # Calculate Cartesian coordinates
        lam_rad = np.deg2rad(lam_chunk)
        phi_rad = np.deg2rad(phi_chunk)
        X = r_chunk * np.cos(phi_rad) * np.cos(lam_rad)
        Y = r_chunk * np.cos(phi_rad) * np.sin(lam_rad)
        Z = r_chunk * np.sin(phi_rad)
        pts = np.column_stack((X, Y, Z))

        # Calculate the distance from each point to the line segment (vectorization)
        ab = Pb_cart - Pa_cart
        ab_len2 = np.dot(ab, ab)
        ap = pts - Pa_cart[np.newaxis, :]
        t = np.dot(ap, ab) / ab_len2
        t_clamped = np.clip(t, 0.0, 1.0)
        closest = Pa_cart[np.newaxis, :] + (t_clamped[:, np.newaxis] * ab[np.newaxis, :])
        dists = np.linalg.norm(pts - closest, axis=1)

        # Filter width
        mask_linear[start:end] = dists <= (width / 2.0)
        print(f"processed{end}/{num_tesseroids}points, Current cumulative number of matches: {np.count_nonzero(mask_linear)}", end='\r')

    print(f"\nThe number of required tesseroids is:{np.count_nonzero(mask_linear)}")
    linear_coords = gridding_tess[mask_linear]

    density_linear = density * np.ones((linear_coords.shape[0], 1))
    linear_tess = np.hstack((linear_coords, density_linear))

    return linear_tess

if __name__ == "__main__":

    # Gridding Options
    region_size = [-180, 180, 40, 85, r_0, r_0-50e3]
    unit_nums   = [720, 90, 50]

    # Total Gridding
    gridding_tess = gridding_tesseroids(region_size, unit_nums)

    # Set the density contrast of different structures; based on crustal density: 2550 kg/m3
    density_mantle = 670
    density_faults = 500
    density_ejects = -250
    density_linear = 400

    # Displacement of the mantle layer
    mantle_disp1_1 = find_polar_ring_stru(gridding_tess, radius_inner=320e3, radius_outer=r_0, 
                                        top=r_0-40e3, bottom=r_0-42e3, density=density_mantle)   
    mantle_disp1_2 = find_polar_ring_stru(gridding_tess, radius_inner=324e3, radius_outer=r_0, 
                                        top=r_0-38e3, bottom=r_0-40e3, density=density_mantle)   

    mantle_disp2_1 = find_polar_ring_stru(gridding_tess, radius_inner=455e3, radius_outer=r_0, 
                                        top=r_0-36e3, bottom=r_0-38e3, density=density_mantle)   
    mantle_disp2_2 = find_polar_ring_stru(gridding_tess, radius_inner=459e3, radius_outer=r_0, 
                                        top=r_0-34e3, bottom=r_0-36e3, density=density_mantle)

    # Crustal ring faults: (1), (2)
    fault_ORR = find_polar_ring_stru(gridding_tess, radius_inner=324e3, radius_outer=342e3, 
                                    top=r_0, bottom=r_0-38e3, density=density_faults/4)  # 65°; The equivalent gravitational effect should be 1/2
    fault_CR = find_polar_ring_stru(gridding_tess, radius_inner=459e3, radius_outer=484e3, 
                                    top=r_0, bottom=r_0-34e3, density=density_faults/4)  # 55°; The equivalent gravitational effect should be 1/2

    # Isolated ring structure: (3)
    isolated_ring = find_ring_structures(gridding_tess, center=[-37.5, 67.5], radius_inner=100e3, radius_outer=120e3, 
                                        top=r_0-5e3, bottom=r_0-10e3, density=density_faults)

    # Broken ring structures: (4), (5), (6)
    broken_ring_1 = find_polar_radial_stru(gridding_tess, azimuth_low=-76, azimuth_high=-70, radius_inner=590e3, radius_outer=603e3, 
                                        top=r_0-2e3, bottom=r_0-5e3, density=density_faults)
    broken_ring_2 = find_polar_radial_stru(gridding_tess, azimuth_low=-93, azimuth_high=-87, radius_inner=590e3, radius_outer=605e3, 
                                        top=r_0-2e3, bottom=r_0-5e3, density=density_faults)
    broken_ring_3 = find_polar_radial_stru(gridding_tess, azimuth_low=-110, azimuth_high=-104, radius_inner=595e3, radius_outer=610e3, 
                                        top=r_0-2e3, bottom=r_0-5e3, density=density_faults)

    # Intersecting linear structures: (7), (8), (9)
    linear_body_1 = find_linear_structures(gridding_tess, point_a=[157.6, 68.5, r_0-10e3], point_b=[125.5, 62.6, r_0-5e3], 
                                        width=15e3, density=density_linear)
    linear_body_2 = find_linear_structures(gridding_tess, point_a=[146.5, 64, r_0-6e3], point_b=[131.8, 68.4, r_0-9e3], 
                                        width=15e3, density=density_linear)
    linear_body_3 = find_linear_structures(gridding_tess, point_a=[25, 64, r_0-7e3], point_b=[52, 72, r_0-10e3], 
                                        width=15e3, density=density_linear)

    # Broken radial structure: (10)
    broken_radial_1 = find_polar_radial_stru(gridding_tess, azimuth_low=58, azimuth_high=60, radius_inner=570e3, radius_outer=603e3, 
                                    top=r_0-2e3, bottom=r_0-7e3, density=density_ejects)
    broken_radial_2 = find_polar_radial_stru(gridding_tess, azimuth_low=58, azimuth_high=60, radius_inner=636e3, radius_outer=669e3, 
                                    top=r_0-2e3, bottom=r_0-7e3, density=density_ejects)
    broken_radial_3 = find_polar_radial_stru(gridding_tess, azimuth_low=58, azimuth_high=60, radius_inner=702e3, radius_outer=735e3, 
                                    top=r_0-2e3, bottom=r_0-7e3, density=density_ejects)

    # Radial structures: (11), (12), (13), (14)
    radial_1 = find_polar_radial_stru(gridding_tess, azimuth_low=48, azimuth_high=50, radius_inner=600e3, radius_outer=790e3, 
                                    top=r_0-2e3, bottom=r_0-7e3, density=density_faults)
    radial_2 = find_polar_radial_stru(gridding_tess, azimuth_low=38, azimuth_high=40, radius_inner=540e3, radius_outer=690e3, 
                                    top=r_0-2e3, bottom=r_0-7e3, density=density_faults)
    radial_3 = find_polar_radial_stru(gridding_tess, azimuth_low=28, azimuth_high=30, radius_inner=555e3, radius_outer=720e3, 
                                    top=r_0-2e3, bottom=r_0-7e3, density=density_ejects)
    radial_4 = find_polar_radial_stru(gridding_tess, azimuth_low=-122, azimuth_high=-120, radius_inner=540e3, radius_outer=780e3, 
                                    top=r_0-2e3, bottom=r_0-7e3, density=density_ejects)

    # Broken radial structure: (15)
    broken_radial_4 = find_polar_radial_stru(gridding_tess, azimuth_low=-132, azimuth_high=-130, radius_inner=600e3, radius_outer=644e3, 
                                    top=r_0-2e3, bottom=r_0-7e3, density=density_faults)
    broken_radial_5 = find_polar_radial_stru(gridding_tess, azimuth_low=-132, azimuth_high=-130, radius_inner=688e3, radius_outer=732e3, 
                                    top=r_0-2e3, bottom=r_0-7e3, density=density_faults)
    broken_radial_6 = find_polar_radial_stru(gridding_tess, azimuth_low=-132, azimuth_high=-130, radius_inner=776e3, radius_outer=820e3, 
                                    top=r_0-2e3, bottom=r_0-7e3, density=density_faults)

    # Radial structures: (16), (17)
    radial_5 = find_polar_radial_stru(gridding_tess, azimuth_low=-138, azimuth_high=-136, radius_inner=540e3, radius_outer=720e3, 
                                    top=r_0-2e3, bottom=r_0-7e3, density=density_faults)
    radial_6 = find_polar_radial_stru(gridding_tess, azimuth_low=-147, azimuth_high=-145, radius_inner=610e3, radius_outer=780e3, 
                                    top=r_0-2e3, bottom=r_0-7e3, density=density_ejects)
    
    # Recombine the tesseroids
    Model_tesseroids_tuple = (mantle_disp1_1, mantle_disp1_2, mantle_disp2_1, mantle_disp2_2, 
                            fault_ORR, fault_CR, isolated_ring, broken_ring_1, broken_ring_2, broken_ring_3, 
                            linear_body_1, linear_body_2, linear_body_3, radial_1, radial_2, radial_3, radial_4, radial_5, radial_6,
                            broken_radial_1, broken_radial_2, broken_radial_3, broken_radial_4, broken_radial_5, broken_radial_6)
    Model_tesseroids = np.vstack(Model_tesseroids_tuple)

    # Reset the reference radius
    Model_tesseroids[:, 4] = Model_tesseroids[:, 4] - r_0
    Model_tesseroids[:, 5] = Model_tesseroids[:, 5] - r_0

    Model_tesseroids[:, 4] = Model_tesseroids[:, 4] - delta_r
    Model_tesseroids[:, 5] = Model_tesseroids[:, 5] - delta_r

    # Save the data of tesseroids list
    np.savetxt('model_polar_inputs.txt', Model_tesseroids, fmt='%.6f', delimiter=' ')