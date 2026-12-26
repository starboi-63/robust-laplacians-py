# Robust Laplacians for meshes and point clouds

This fork of [Nicholas Sharp's Python package](https://github.com/nmwsharp/robust-laplacians-py) adds Arman Maesumi's bilateral neighborhoods for point cloud Laplacians.

![Eigenvectors of a point cloud Laplacian](teaser_cloud.jpg)

For a triangle mesh or point cloud, the package computes a sparse Laplace matrix `L` and a diagonal lumped mass matrix `M`. The algorithm uses intrinsic Delaunay triangulation and intrinsic mollification to handle nonmanifold meshes and degenerate triangles. The strong form of the Laplacian is `M⁻¹L`.

The Laplace matrix `L` is positive semidefinite. Its sign convention is opposite to that of libigl's `igl.cotmatrix`.

See [A Laplacian for Nonmanifold Triangle Meshes](http://www.cs.cmu.edu/~kmcrane/Projects/NonmanifoldLaplace/NonmanifoldLaplace.pdf) by [Nicholas Sharp](http://nmwsharp.com) and [Keenan Crane](http://keenan.is/here) (SGP 2020) and the [C++ implementation and demo](https://github.com/nmwsharp/nonmanifold-laplacian).

## Installation

Building this fork requires Git and a C++ compiler. SciPy provides the sparse matrix types.

```shell
pip install scipy git+https://github.com/starboi-63/robust-laplacians-py.git
```

## Examples

### Bilateral neighborhoods

Supplying surface normals selects bilateral neighborhoods by default. On the unit sphere, each point's position equals its outward unit normal.

```py
import numpy as np
import robust_laplacian

points = np.random.default_rng(0).normal(size=(1000, 3))
points /= np.linalg.norm(points, axis=1, keepdims=True)
L, M = robust_laplacian.point_cloud_laplacian(points, normals=points)
```

### Point cloud eigenvectors

Read point positions from `cloud.ply` and visualize the first 10 Laplacian eigenvectors with [Polyscope](https://polyscope.run/py/).

```shell
pip install plyfile polyscope
```

```py
import numpy as np
import polyscope as ps
import robust_laplacian
import scipy.sparse.linalg as sla
from plyfile import PlyData

vertices = PlyData.read("cloud.ply")["vertex"]
points = np.column_stack([vertices[axis] for axis in "xyz"])

L, M = robust_laplacian.point_cloud_laplacian(points)
n_eig = 10
evals, evecs = sla.eigsh(L, n_eig, M, sigma=1e-8)

ps.init()
ps_cloud = ps.register_point_cloud("my cloud", points)
for i in range(n_eig):
    ps_cloud.add_scalar_quantity(f"eigenvector_{i}", evecs[:, i], enabled=True)
ps.show()
```

## API

Both functions return `L, M` as SciPy sparse matrices. The parameter `mollify_factor` controls intrinsic mollification. Set it to `0` to disable mollification.

- `mesh_laplacian(verts, faces, mollify_factor=1e-5)`
  - `verts` is a V × 3 NumPy array of vertex positions.
  - `faces` is an F × 3 NumPy array of triangle vertex indices starting at zero.
- `point_cloud_laplacian(points, mollify_factor=1e-5, n_neighbors=30, normals=None, neighborhood_mode="auto", position_scale=None, normal_weight=1.0)`
  - `points` is an N × 3 NumPy array of point positions.
  - `n_neighbors` is the number of nearest neighbors used for each local triangulation.
  - `normals` is an optional N × 3 NumPy array of surface normals. If omitted, the algorithm estimates normals from local neighborhoods.
  - `neighborhood_mode` selects the distance metric. `"euclidean"` uses positions alone. `"bilateral"` requires normals and uses Euclidean distance in the space `[x / h, √λ n]` for position `x` and unit normal `n`. The default `"auto"` selects `"bilateral"` when normals are supplied and `"euclidean"` otherwise.
  - `position_scale` sets the spatial scale `h`. By default, `h` is the median distance to the *k*th nearest Euclidean neighbor over all points, where `k = n_neighbors`.
  - `normal_weight` sets the weight `λ`. Larger values penalize differences in surface normals more heavily during neighbor selection.

## Known limitations

Local Delaunay triangulation can fail for collinear or otherwise degenerate point clouds.

## Dependencies

The package uses [geometry-central](https://geometry-central.net) for Laplacian construction, [pybind11](https://github.com/pybind/pybind11) for Python bindings, [nanoflann](https://github.com/jlblancoc/nanoflann) for bilateral neighbor searches, and [jc_voronoi](https://github.com/JCash/voronoi) for planar Delaunay triangulation.

## Citation

If you use this algorithm in academic work, please cite the original paper.

```
@article{Sharp:2020:LNT,
  author={Nicholas Sharp and Keenan Crane},
  title={{A Laplacian for Nonmanifold Triangle Meshes}},
  journal={Computer Graphics Forum (SGP)},
  volume={39},
  number={5},
  year={2020}
}
```
