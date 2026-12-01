"""The spatial-adapter patch against RF-DETR's REAL TransformerDecoderLayer (needs CUDA: MSDeformAttn)."""
import copy
import types

import pytest
import torch

pytest.importorskip('rfdetr')
if not torch.cuda.is_available():
    pytest.skip('MSDeformAttn needs CUDA', allow_module_level=True)

from rfdetr.models.transformer import TransformerDecoderLayer

from models.motip.spatial_adapter import _depth_forward_post


def _real_layer_inputs(d=256, nq=30, side=20):
    torch.manual_seed(0)
    dev = 'cuda'
    layer = TransformerDecoderLayer(d, 8, 8, dim_feedforward=512, dropout=0.0, num_feature_levels=1, dec_n_points=4, group_detr=1).to(dev).eval()
    hw = side * side
    kw = dict(memory_key_padding_mask=torch.zeros(2, hw, dtype=torch.bool, device=dev), query_pos=torch.randn(2, nq, d, device=dev),
              reference_points=torch.rand(2, nq, 1, 4, device=dev), spatial_shapes=torch.tensor([[side, side]], device=dev),
              level_start_index=torch.tensor([0], device=dev))
    return layer, torch.randn(2, nq, d, device=dev), torch.randn(2, hw, d, device=dev), kw


def test_patched_forward_equals_real_layer_without_depth_and_at_zero_init():
    layer, tgt, mem, kw = _real_layer_inputs()
    d = tgt.shape[-1]
    with torch.no_grad():
        ref = layer.forward_post(tgt, mem, **kw)
        p = copy.deepcopy(layer)
        p.forward_post = types.MethodType(_depth_forward_post, p)
        assert torch.equal(p.forward_post(tgt, mem, **kw), ref)                       # no depth context: bit-identical
        p.cross_attn_depth = torch.nn.MultiheadAttention(d, 8, batch_first=True).cuda()
        torch.nn.init.zeros_(p.cross_attn_depth.out_proj.weight); torch.nn.init.zeros_(p.cross_attn_depth.out_proj.bias)
        p.dropout_depth = torch.nn.Dropout(0.0); p.norm_depth = torch.nn.LayerNorm(d).cuda().eval()
        p._depth_ctx = (torch.randn(2, 50, d, device='cuda'), torch.zeros(2, 50, dtype=torch.bool, device='cuda'))
        assert torch.allclose(p.forward_post(tgt, mem, **kw), ref, atol=1e-5)          # zero-init depth attention: baseline
