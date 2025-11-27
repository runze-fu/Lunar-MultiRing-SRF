import numpy as np
import pyshtools as pysh

def coef_filter(coef, lmin, lmax, keep_one=True):
    """
    Inputs:
        coef: Spherical harmonic coefficient
        lmin: minimum degree
        lmax: maximum degree
        keep_one: Whether to keep the first degree
    Outputs:
        coef_filtered: The coefficient after filtering
    """
    coef_filtered = coef.copy()  
    
    if keep_one == True:  # keep the first degree
        coef_filtered.coeffs[:, 1:lmin, :] = 0. # Degrees lower than lmin are set to zero
        coef_filtered.coeffs[:, lmax:, :] = 0.  # Degrees higher than lmax are set to zero
    elif keep_one == None:
        coef_filtered.coeffs[:, 0:lmin, :] = 0. # Do not keep the first degree
        coef_filtered.coeffs[:, lmax:, :] = 0.  
    else:
        raise TypeError("The type of the 'keep_one' should be True or None")
    
    return coef_filtered

def rotate_spherical_coords(Coords_matrix, rotate_angle, rotate_type, max_radius):
    """
    Inputs:
        Coords_matrix: (3*samples) ---> (lam; phi; r)   numpy.array
        rotate_angle: [lam_angle, phi_angle]
        rotate_type: 'zy' or 'yz'  
        max_radius: The radius of the planet
    Outputs:
        Coords_matrix_rotated: (lam_rotated; phi_rotated; r_rotated)
    """
    # Prior process
    lam_rad = np.deg2rad(Coords_matrix[0, :])
    phi_rad = np.deg2rad(Coords_matrix[1, :])
    r = Coords_matrix[2, :]

    # Convert to Cartesian coordinates
    X = r * np.cos(phi_rad) * np.cos(lam_rad)
    Y = r * np.cos(phi_rad) * np.sin(lam_rad)
    Z = r * np.sin(phi_rad)
    Coords_cart = np.vstack((X, Y, Z))

    # Rotation Matrix
    lam_angle, phi_angle = np.deg2rad(rotate_angle[0]), np.deg2rad(rotate_angle[1])
    Rz = np.array([[np.cos(lam_angle), -np.sin(lam_angle), 0],
                   [np.sin(lam_angle), np.cos(lam_angle), 0],
                   [0, 0, 1]])
    Ry = np.array([[np.cos(phi_angle), 0, np.sin(phi_angle)],
                   [0, 1, 0],
                   [-np.sin(phi_angle), 0, np.cos(phi_angle)]])
    if rotate_type == "zy":
        R = Ry @ Rz  # In matrix multiplication, right multiplication is done first
    elif rotate_type == 'yz':
        R = Rz @ Ry
    else:
        print('Rotation type error!')

    # Apply rotation
    Coords_cart_rotated = R @ Coords_cart
    X_rotated = np.clip(Coords_cart_rotated[0,:], -max_radius, max_radius)
    Y_rotated = np.clip(Coords_cart_rotated[1,:], -max_radius, max_radius)
    Z_rotated = np.clip(Coords_cart_rotated[2,:], -max_radius, max_radius)

    # Convert to Spherical coordinates (degrees)
    r_rotated = np.sqrt(X_rotated**2 + Y_rotated**2 + Z_rotated**2)
    lam_rotated = np.rad2deg(np.arctan2(Y_rotated, X_rotated))
    phi_rotated = np.rad2deg(np.arcsin(Z_rotated / r_rotated))

    Coords_matrix_rotated = np.vstack((lam_rotated, phi_rotated, r_rotated))

    return Coords_matrix_rotated