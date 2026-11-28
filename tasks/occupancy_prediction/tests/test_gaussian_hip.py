from tasks.occupancy_prediction.gaussianformer.ops import hip_source_compat


def test_loss_remaps_free_and_preserves_upstream():
    from tasks.occupancy_prediction.gaussianformer.adapter import mapped_loss_config

    native = dict(num_classes=18, empty_label=17, lovasz_ignore=17,
                  manual_class_weight=list(range(18)))
    mapped = mapped_loss_config(native)
    assert mapped["num_classes"] == 17
    assert mapped["empty_label"] == mapped["lovasz_ignore"] == 16
    assert mapped["manual_class_weight"] == list(range(1, 18))
    assert native["num_classes"] == 18
    assert native["manual_class_weight"] == list(range(18))


def test_sparse_features_return_to_duplicate_anchors():
    import pytest
    import torch

    from tasks.occupancy_prediction.gaussianformer.sparse import anchor_features

    coords = torch.tensor([[1, 2, 0, 1], [0, 1, 2, 3], [0, 2, 1, 0]])
    anchors = coords[[1, 0, 1, 2]]
    features = torch.tensor([[2.], [3.], [5.]], requires_grad=True)
    output = anchor_features(features, coords, anchors, [4, 4, 4])
    assert output.tolist() == [[3.], [2.], [3.], [5.]]
    output.sum().backward()
    assert features.grad.tolist() == [[1.], [2.], [1.]]
    with pytest.raises(RuntimeError, match="anchor"):
        anchor_features(features, coords, torch.tensor([[0, 3, 3, 3]]), [4, 4, 4])


def test_private_hip_source_conversion(tmp_path):
    source = tmp_path / "operator.cu"
    source.write_text('#include "device_launch_parameters.h"\n'
                      '#include <THC/THCAtomics.cuh>\n'
                      'kernel<C> << <1, 256 >> > (x);\n')
    changes = hip_source_compat(tmp_path)
    assert list(changes) == ["operator.cu"]
    assert source.read_text() == ('#include <hip/hip_runtime.h>\n'
                                  '#include <ATen/cuda/Atomic.cuh>\n'
                                  'kernel<C> <<<1, 256 >>> (x);\n')
    assert hip_source_compat(tmp_path) == {}


def test_deformable_launch_bounds(tmp_path):
    source = tmp_path / "operator.cu"
    source.write_text('__global__ void deformable_aggregation_kernel(float* x) {}\n'
                      '__global__ void deformable_aggregation_grad_kernel(float* x) {}\n')
    hip_source_compat(tmp_path)
    assert source.read_text().count('__launch_bounds__(512)') == 2


def test_mmcv_half_compatibility_is_recorded_once(tmp_path):
    import hashlib
    import json

    from tasks.occupancy_prediction.gaussianformer.dependencies import half_compat

    path = tmp_path / "mmcv/ops/csrc/common/cuda/carafe_cuda_kernel.cuh"
    path.parent.mkdir(parents=True)
    before = "__PHALF(val) += __shfl_down(val, offset);"
    path.write_text(before)
    receipt = tmp_path / "compatibility.json"
    receipt.write_text("[]")
    half_compat(tmp_path)
    after = path.read_text()
    assert "static_cast<__half>(__PHALF(val))" in after
    half_compat(tmp_path)
    records = json.loads(receipt.read_text())
    assert len(records) == 1
    assert records[0]["before"] == hashlib.sha256(before.encode()).hexdigest()
    assert records[0]["after"] == hashlib.sha256(after.encode()).hexdigest()


def test_sparse_grid_covers_upper_z(tmp_path):
    import ast
    import os
    from pathlib import Path
    from types import SimpleNamespace

    import pytest
    import torch

    from tasks.occupancy_prediction.common.compat import prepare
    from tasks.occupancy_prediction.gaussianformer.sparse import anchor_features

    root = Path(os.environ.get("OCC_UPSTREAM", "temp/occupancy-upstream")) / "gaussianformer"
    if not root.exists():
        pytest.skip("Pinned upstream not fetched")
    from tasks.occupancy_prediction.gaussianformer.adapter import SPARSE_GEOMETRY_COMPAT
    work = prepare(root, tmp_path / "native", SPARSE_GEOMETRY_COMPAT)
    source = work / "model/encoder/gaussian_encoder/spconv3d_module.py"
    cls = next(n for n in ast.parse(source.read_text()).body if isinstance(n, ast.ClassDef))
    forward = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
    captured = {}

    def sparse_tensor(features, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(features=features, indices=kwargs["indices"])

    namespace = {"torch": torch, "spconv": SimpleNamespace(SparseConvTensor=sparse_tensor),
                 "anchor_features": anchor_features}
    exec(compile(ast.Module(body=[forward], type_ignores=[]), str(source), "exec"), namespace)
    self = SimpleNamespace(get_xyz=lambda a: a, pc_range=torch.tensor([-40., -40., -4., 40., 40., 2.4]),
                           grid_size=torch.tensor([.5, .5, .5]), layer=lambda a: a, output_proj=lambda a: a)
    namespace["forward"](self, torch.ones(1, 1, 4), torch.tensor([[[39.99, 39.99, 2.39]]]))
    assert captured["spatial_shape"] == [160, 160, 13]
    assert captured["indices"][0].tolist() == [0, 159, 159, 12]
