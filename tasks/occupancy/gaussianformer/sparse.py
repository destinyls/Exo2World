"""Restore per-Gaussian features after native sparse voxel coalescing."""


def anchor_features(features, output_indices, anchor_indices, spatial_shape):
    import torch

    if torch.equal(output_indices, anchor_indices):
        return features

    def keys(indices):
        key = indices[:, 0].long()
        for axis, extent in enumerate(spatial_shape, 1):
            key = key * extent + indices[:, axis].long()
        return key

    sorted_keys, order = keys(output_indices).sort()
    wanted = keys(anchor_indices)
    positions = torch.searchsorted(sorted_keys, wanted)
    if not len(sorted_keys) or (positions >= len(sorted_keys)).any():
        raise RuntimeError("Sparse convolution lost an anchor voxel")
    if not torch.equal(sorted_keys[positions], wanted):
        raise RuntimeError("Sparse convolution output coordinates do not cover anchors")
    return features[order[positions]]
