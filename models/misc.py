# Copyright (c) Ruopeng Gao. All Rights Reserved.

import torch
import torchvision
import copy
import math
import torch.nn as nn

from utils.misc import is_main_process, is_distributed


# Several calculation functions that are used in multiple model structures:

def pos_to_pos_embed(pos, num_pos_feats: int = 64, temperature: int = 10000, scale: float = 2 * math.pi):
    pos = pos * scale
    dim_i = torch.arange(num_pos_feats, dtype=torch.float32, device=pos.device)
    dim_i = temperature ** (2 * (torch.div(dim_i, 2, rounding_mode="trunc")) / num_pos_feats)
    pos_embed = pos[..., None] / dim_i      # (N, M, n_feats) or (B, N, M, n_feats)
    pos_embed = torch.stack((pos_embed[..., 0::2].sin(), pos_embed[..., 1::2].cos()), dim=-1)
    pos_embed = torch.flatten(pos_embed, start_dim=-3)
    return pos_embed


def label_to_one_hot(labels: torch.Tensor, n_classes: int, dtype=torch.float32):
    one_hot = torch.eye(n=n_classes, device=labels.device, dtype=dtype)[labels]
    return one_hot


def inverse_sigmoid(x, eps=1e-5):
    """
    if      x = 1/(1+exp(-y))
    then    y = ln(x/(1-x))
    Args:
        x:
        eps:

    Returns:

    """
    x = x.clamp(min=0, max=1)
    x1 = x.clamp(min=eps)
    x2 = (1 - x).clamp(min=eps)
    return torch.log(x1/x2)


def interpolate(input, size=None, scale_factor=None, mode="nearest", align_corners=None):
    # type: (Tensor, Optional[List[int]], Optional[float], str, Optional[bool]) -> Tensor
    """
    Equivalent to nn.functional.interpolate, but with support for empty batch sizes.
    This will eventually be supported natively by PyTorch, and this
    class can go away.
    """
    # if float(torchvision.__version__[:3]) < 0.7:
    #     if input.numel() > 0:
    #         return torch.nn.functional.interpolate(
    #             input, size, scale_factor, mode, align_corners
    #         )
    #
    #     output_shape = _output_size(2, input, size, scale_factor)
    #     output_shape = list(input.shape[:-2]) + list(output_shape)
    #     if float(torchvision.__version__[:3]) < 0.5:
    #         return _NewEmptyTensorOp.apply(input, output_shape)
    #     return _new_empty_tensor(input, output_shape)
    # else:
    return torchvision.ops.misc.interpolate(input, size, scale_factor, mode, align_corners)


@torch.no_grad()
def accuracy(output, target, topk=(1,)):
    """Computes the precision@k for the specified values of k"""
    if target.numel() == 0:
        return [torch.zeros([], device=output.device)]
    maxk = max(topk)
    batch_size = target.size(0)

    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))

    res = []
    for k in topk:
        correct_k = correct[:k].view(-1).float().sum(0)
        res.append(correct_k.mul_(100.0 / batch_size))
    return res


def load_detr_pretrain(model: nn.Module, pretrain_path: str, num_classes: int | None, default_class_idx: int | None = None):
    pretrain_model = torch.load(pretrain_path, map_location=lambda storage, loc: storage, weights_only=False)
    pretrain_state_dict = pretrain_model["model"]
    detr_state_dict = dict()
    model_state_dict = model.state_dict()
    for k, v in pretrain_state_dict.items():
        # Prefer detr.base.k (RF-DETR wrapper stores LWDETR as self.base);
        # fall back to detr.k for D-DETR which stores directly under self.detr.
        base_key = "detr.base." + k
        plain_key = "detr." + k
        detr_state_dict[base_key if base_key in model_state_dict else plain_key] = v

    for k, v in detr_state_dict.items():
        if "class_embed" in k:
            if num_classes is None:
                num_classes = len(detr_state_dict[k])
            if len(detr_state_dict[k]) == 91:   # Pretrained in coco:
                if num_classes == 1:
                    if default_class_idx is None:   # People
                        detr_state_dict[k] = detr_state_dict[k][1:2]
                    else:
                        detr_state_dict[k] = detr_state_dict[k][default_class_idx:default_class_idx+1]
                else:
                    # print(">>>> Because the num_classes is not 1, we do not use the pretrained class head.")
                    # detr_state_dict[k] = model_state_dict[k]
                    raise NotImplementedError(f"Do not support detr pretrain loading for num_classes={num_classes}")
            elif num_classes == len(detr_state_dict[k]):    # Just fine for the classifier:
                pass
            elif k in model_state_dict and model_state_dict[k].shape == detr_state_dict[k].shape:
                # Shape already matches (e.g. RF-DETR stores num_classes+1 internally).
                pass
            elif k in model_state_dict and model_state_dict[k].shape != detr_state_dict[k].shape:
                # Class head size mismatch -- skip it, use model init weights.
                detr_state_dict[k] = model_state_dict[k]
            elif k not in model_state_dict:
                pass  # extra group_detr groups not present in this model
            else:
                raise NotImplementedError(f"Pretrained detr has a class head for {len(detr_state_dict[k])} classes, "
                                          f"we do not support this pretrained model.")
        # # For Detect Query:
        # if "query_embed" in k:
        #     if len(detr_state_dict[k]) != len(model_state_dict[k]):
        #         # missmatch for num of det queries
        #         print(">>>> Because the num of det queries is not matched, "
        #               "we only use a part of the pretrained query embed.")
        #         detr_state_dict[k] = model_state_dict[k]
        #     else:
        #         pass
        # for DINO:
        if "label_enc" in k:
            if len(detr_state_dict[k]) != len(model_state_dict[k]):
                # missmatch for num classes
                if len(model_state_dict[k]) == 2:   # 1 class
                    detr_state_dict[k] = torch.cat((detr_state_dict[k][1:2], detr_state_dict[k][91:92]), dim=0)
                else:
                    raise NotImplementedError(f"Do not implement the pretrain loading processing for num_classes={num_classes}")
                    pass

    # Transfer the pre-trained parameters to the model state dict.
    skipped_keys = []
    for k, v in detr_state_dict.items():
        if k not in model_state_dict:
            skipped_keys.append(k)
            continue
        if model_state_dict[k].shape != v.shape:
            # Shape mismatch (e.g. refpoint_embed/query_feat are 13x wider
            # in a group_detr=13 checkpoint than in a group_detr=1 model).
            # Truncate/pad along dim 0 to match the model shape.
            tgt_shape = model_state_dict[k].shape
            if v.shape[1:] == tgt_shape[1:] and v.shape[0] >= tgt_shape[0]:
                v = v[:tgt_shape[0]]
            else:
                skipped_keys.append(k)
                continue
        model_state_dict[k] = v
    if skipped_keys:
        print(f"[WARNING] load_detr_pretrain: skipping {len(skipped_keys)} keys not in MOTIP model: {skipped_keys}")
    # Load the model state dict.
    model.load_state_dict(state_dict=model_state_dict, strict=True)
    return


def save_checkpoint(model, path, states: dict, optimizer, scheduler, only_detr: bool = False):
    if is_main_process():   # only save the model in the main process.
        model = get_model(model)
        if only_detr:
            model = model.detr
        save_state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict() if optimizer is not None else None,
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "states": states,
        }
        torch.save(save_state, path)
    return


def load_checkpoint(model, path, states=None, optimizer=None, scheduler=None):
    load_state = torch.load(path, map_location=lambda storage, loc: storage, weights_only=False)
    model_state = load_state["model"]

    # D-DETR COCO pretrain checkpoint (has bbox_embed keys)
    if "bbox_embed.0.layers.0.weight" in model_state:
        load_detr_pretrain(model=model, pretrain_path=path, num_classes=None)
        return
    # Stage-1 only_detr checkpoint saved without "detr." prefix (any framework)
    elif not any(k.startswith("detr.") for k in model_state):
        load_detr_pretrain(model=model, pretrain_path=path, num_classes=None)
        return
    else:
        resize_rel_pos_embeds(model, model_state)
        # SPATIAL_ANCHOR_SCALE_INIT adds `anchor_scale`; checkpoints trained without it keep the initial value.
        # RINK_ANCHOR adds the `rink_anchor.*` parameters; likewise filled from the model's own (zero-init) values.
        # TEAM_CUE adds `team_cue.*` (incl. the kit statistics buffers): filled from the model's own values.
        _own = model.state_dict()
        for _k in _own:
            if (_k in ("anchor_scale", "module.anchor_scale")
                    or _k.startswith(("rink_anchor.", "module.rink_anchor.", "team_cue.", "module.team_cue.",
                                      "id_embed_head.", "module.id_embed_head.",
                                      "temporal_adapter.", "module.temporal_adapter.",
                                      "detr.prior_queries.", "module.detr.prior_queries."))
                    or ".lookahead." in _k or ".rink_dist_bias." in _k or ".feet_y_bias." in _k
                    or ".spatial_adapter." in _k or ".cross_attn_depth." in _k or ".norm_depth." in _k) \
                    and _k not in model_state:
                model_state[_k] = _own[_k].clone()
        model.load_state_dict(model_state)

    if optimizer is not None:
        optimizer.load_state_dict(load_state["optimizer"])
    if scheduler is not None:
        scheduler.load_state_dict(load_state["scheduler"])
    if states is not None:
        states.update(load_state["states"])
    return


def resize_rel_pos_embeds(model, model_state: dict):
    """Fit checkpoint ID-decoder rel_pos_embeds [layers, REL_PE_LENGTH, heads] to the model's REL_PE_LENGTH.

    Longer: new gaps are initialised from the longest learned gap (so they start out behaving like it and
    are learned from windows longer than the old length). Shorter: truncated, which drops long-gap weights.
    """
    # Called before accelerator.prepare(), so the model may not be DDP-wrapped yet even when distributed.
    target = dict((model.module if hasattr(model, "module") else model).named_parameters())
    for k in [k for k in model_state if k.endswith("rel_pos_embeds")]:
        if k not in target or model_state[k].shape == target[k].shape:
            continue
        old, new_len = model_state[k], target[k].shape[1]
        if new_len > old.shape[1]:
            pad = old[:, -1:, :].expand(-1, new_len - old.shape[1], -1)
            model_state[k] = torch.cat([old, pad], dim=1).contiguous()
        else:
            model_state[k] = old[:, :new_len, :].contiguous()
        print(f"[load_checkpoint] resized {k}: REL_PE_LENGTH {old.shape[1]} -> {new_len}"
              + (" (TRUNCATED: long-gap weights dropped)" if new_len < old.shape[1] else ""))


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


def get_model(model):
    return model.module if is_distributed() else model

# For previous version of MOTIP models:
def load_previous_checkpoint(model, path, states=None, optimizer=None, scheduler=None):
    assert states is None and optimizer is None and scheduler is None, \
        "The states, optimizer, and scheduler should be None for the previous version of MOTIP models."

    load_state = torch.load(path, map_location=lambda storage, loc: storage)
    model_state = load_state["model"]
    transfer_states = dict()

    if "bbox_embed.0.layers.0.weight" in model_state:
        load_detr_pretrain(model=model, pretrain_path=path, num_classes=None)
        return
    else:
        for k, v in model_state.items():
            if "detr" in k:
                transfer_states[k] = v
            elif "seq_decoder" in k:
                transfer_k = k
                transfer_k = transfer_k.replace("seq_decoder.", "")
                if "trajectory_feature_adapter" in transfer_k:
                    transfer_k = transfer_k.replace("trajectory_feature_adapter", "trajectory_modeling.adapter")
                    if "norm" in transfer_k:
                        transfer_k = transfer_k.replace("adapter.", "")
                elif "trajectory_augmentation" in transfer_k:
                    transfer_k = transfer_k.replace("trajectory_augmentation.trajectory_ffn", "trajectory_modeling.ffn")
                    if "ffn.norm" in transfer_k:
                        transfer_k = transfer_k.replace("ffn.norm", "ffn_norm")
                elif "related_temporal_embeds" in transfer_k:
                    transfer_k = transfer_k.replace("related_temporal_embeds", "rel_pos_embeds")
                elif "embed_to_word" in transfer_k:
                    for _ in range(0, 6):
                        _transfer_k = transfer_k
                        _transfer_k = _transfer_k.replace("embed_to_word", f"embed_to_word_layers.{_}")
                        if _transfer_k in transfer_states:
                            print(f"Key '{_transfer_k}' is already in the transfer states.")
                        transfer_states[_transfer_k] = v
                    continue
                elif "decoder_layers" in transfer_k:
                    transfer_k = transfer_k.replace("decoder_layers", "cross_attn_layers")
                elif ".norm_layers" in transfer_k:
                    transfer_k = transfer_k.replace("norm_layers", "cross_attn_norm_layers")
                elif "self_attn_layers" in transfer_k:
                    pass
                elif "self_norm_layers" in transfer_k:
                    transfer_k = transfer_k.replace("self_norm_layers", "self_attn_norm_layers")
                elif "ffn_layers" in transfer_k:
                    if "norm" in transfer_k:
                        transfer_k = transfer_k.replace("ffn_layers", "ffn_norm_layers")
                        transfer_k = transfer_k.replace("norm.", "")
                        pass
                else:
                    pass
                if transfer_k in transfer_states:
                    print(f"Key '{transfer_k}' is already in the transfer states.")
                transfer_states[transfer_k] = v
                pass
            else:
                pass
        model.load_state_dict(transfer_states)

    if optimizer is not None:
        optimizer.load_state_dict(load_state["optimizer"])
    if scheduler is not None:
        scheduler.load_state_dict(load_state["scheduler"])
    if states is not None:
        states.update(load_state["states"])
    return
