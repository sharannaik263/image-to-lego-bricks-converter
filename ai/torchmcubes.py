"""Stand-in for the torchmcubes package, which has to be compiled with Visual
Studio and the CUDA toolkit. Same call and same axis order, using scikit-image. Reversing the
vertex axes mirrors the triangles, so their order is reversed to face outwards."""
import numpy as np
from skimage import measure
import torch


def marching_cubes(volume, threshold):
    v = volume.detach().cpu().numpy()
    if not (v.min() < threshold < v.max()):
        return torch.zeros((0, 3)), torch.zeros((0, 3), dtype=torch.long)
    verts, faces, _, _ = measure.marching_cubes(v, threshold)
    return (torch.from_numpy(np.ascontiguousarray(verts[:, ::-1], dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(faces[:, ::-1], dtype=np.int64)))
