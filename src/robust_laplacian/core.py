import numpy as np

from . import robust_laplacian_bindings as rlb

_NEIGHBORHOOD_MODE_EUCLIDEAN = 0
_NEIGHBORHOOD_MODE_BILATERAL = 1
_NEIGHBORHOOD_MODE_CODES = {
    "euclidean": _NEIGHBORHOOD_MODE_EUCLIDEAN,
    "bilateral": _NEIGHBORHOOD_MODE_BILATERAL,
}

def _validate_points_array(points, name):
    if type(points) is not np.ndarray:
        raise ValueError(f"`{name}` should be a numpy array")
    if (len(points.shape) != 2) or (points.shape[1] != 3):
        raise ValueError(f"`{name}` should have shape (V,3), shape is {points.shape}")

def _resolve_neighborhood_mode(normals, neighborhood_mode):
    if neighborhood_mode not in {"auto", "euclidean", "bilateral"}:
        raise ValueError(
            "`neighborhood_mode` must be one of {'auto', 'euclidean', 'bilateral'}"
        )

    if neighborhood_mode == "auto":
        return "bilateral" if normals is not None else "euclidean"

    if neighborhood_mode == "bilateral" and normals is None:
        raise ValueError("`neighborhood_mode='bilateral'` requires `normals`")

    return neighborhood_mode

def mesh_laplacian(verts, faces, mollify_factor=1e-5):

    ## Validate input
    if type(verts) is not np.ndarray:
        raise ValueError("`verts` should be a numpy array")
    if (len(verts.shape) != 2) or (verts.shape[1] != 3):
        raise ValueError("`verts` should have shape (V,3), shape is " + str(verts.shape))
    
    if type(faces) is not np.ndarray:
        raise ValueError("`faces` should be a numpy array")
    if (len(faces.shape) != 2) or (faces.shape[1] != 3):
        raise ValueError("`faces` should have shape (F,3), shape is " + str(faces.shape))

    ## Call the main algorithm from the bindings
    L, M = rlb.buildMeshLaplacian(verts, faces, mollify_factor)

    ## Return the result
    return L, M

def point_cloud_laplacian(points, mollify_factor=1e-5, n_neighbors=30):

    ## Validate input
    if type(points) is not np.ndarray:
        raise ValueError("`points` should be a numpy array")
    if (len(points.shape) != 2) or (points.shape[1] != 3):
        raise ValueError("`points` should have shape (V,3), shape is " + str(points.shape))
    
    ## Call the main algorithm from the bindings
    L, M = rlb.buildPointCloudLaplacian(points, mollify_factor, n_neighbors)

    ## Return the result
    return L, M


def point_cloud_laplacian(
    points,
    mollify_factor=1e-5,
    n_neighbors=30,
    normals=None,
    neighborhood_mode="auto",
    position_scale=None,
    normal_weight=1.0,
):

    ## Validate input
    _validate_points_array(points, "points")
    points = np.ascontiguousarray(points, dtype=np.float64)

    if normals is not None:
        _validate_points_array(normals, "normals")
        if normals.shape[0] != points.shape[0]:
            raise ValueError(
                "`normals` should have shape (V,3) matching `points`, got "
                + str(normals.shape)
                + " for points shape "
                + str(points.shape)
            )
        normals = np.ascontiguousarray(normals, dtype=np.float64)

    neighborhood_mode = _resolve_neighborhood_mode(normals, neighborhood_mode)

    if normals is None:
        L, M = rlb.buildPointCloudLaplacian(points, mollify_factor, n_neighbors)
    else:
        mode_code = _NEIGHBORHOOD_MODE_CODES[neighborhood_mode]
        if neighborhood_mode == "euclidean":
            try:
                L, M = rlb.buildPointCloudLaplacianWithNormals(points, normals, mollify_factor, n_neighbors)
                return L, M
            except TypeError:
                pass

        cxx_position_scale = -1.0 if position_scale is None else position_scale
        L, M = rlb.buildPointCloudLaplacianWithNormals(
            points,
            normals,
            mollify_factor,
            n_neighbors,
            mode_code,
            cxx_position_scale,
            normal_weight,
        )

    return L, M
