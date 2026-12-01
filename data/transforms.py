# Copyright (c) Ruopeng Gao. All Rights Reserved.

import copy
import math
import torch
import einops
import random
from torchvision.transforms import v2
import torchvision.transforms as T
from math import floor
from PIL import Image
from triton.language import dtype

from scipy.optimize import linear_sum_assignment

from utils.box_ops import box_xywh_to_xyxy, box_xyxy_to_cxcywh, box_cxcywh_to_xyxy, pairwise_giou
from .util import is_legal
from . import rink as _rink

# How the trajectory ID-switch augmentation picks the objects whose IDs are exchanged:
SWITCH_MODES = ("uniform", "spatial")


class MultiIdentity:
    def __init__(self):
        return

    def __call__(self, images, annotations, metas):
        return images, annotations, metas


class MultiCompose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, images, annotations, metas):
        for transform in self.transforms:
            images, annotations, metas = transform(images, annotations, metas)
        return images, annotations, metas


class MultiSimulate:
    """
    Simulate a video clip from a sequence of images.
    """
    def __init__(self, max_shift_ratio: float, overflow_bbox: bool):
        self.max_shift_ratio = max_shift_ratio
        self.overflow_bbox = overflow_bbox
        return

    def __call__(self, images, annotations, metas):
        if metas[0]["is_static"] is False:
            return images, annotations, metas
        else:
            # Currently, we simulate a video clip by shifting the images.
            # However, as discussed in MOTIP Appendix C.2, we need more advanced methods to simulate a video clip.

            # Calculate the shift meta infos:
            w, h = images[0].size
            max_x_shift = math.ceil(self.max_shift_ratio * w)
            max_y_shift = math.ceil(self.max_shift_ratio * h)
            x_shift = random.randint(-max_x_shift, max_x_shift)
            y_shift = random.randint(-max_y_shift, max_y_shift)
            # Prepare for the shifted sequence:
            shifted_images, shifted_annotations = [], []
            shifted_images.append(copy.deepcopy(images[0]))
            shifted_annotations.append(copy.deepcopy(annotations[0]))
            # Shifting for the rest images:
            for _idx in range(1, len(images)):
                x_min, x_max = max(0, x_shift), min(w, w + x_shift)
                y_min, y_max = max(0, y_shift), min(h, h + y_shift)
                _image = copy.deepcopy(shifted_images[_idx - 1])
                _ann = copy.deepcopy(shifted_annotations[_idx - 1])
                # Crop:
                _i, _j, _h, _w = y_min, x_min, y_max - y_min, x_max - x_min
                _ann["bbox"] = _ann["bbox"] - torch.tensor([_j, _i, _j, _i])
                _bbox = _ann["bbox"].clone()
                _max_wh = torch.tensor([_w, _h])
                _bbox = torch.min(_bbox.reshape(-1, 2, 2), _max_wh)
                _bbox = _bbox.clamp(min=0)
                _legal_idxs = torch.all(_bbox[:, 1, :] > _bbox[:, 0, :], dim=1)
                # Reshape to the original format:
                _bbox = _bbox.reshape(-1, 4)
                _need_to_select_fields = ["bbox", "category", "id", "visibility"]
                if self.overflow_bbox is False:
                    _ann["bbox"] = _bbox
                for _field in _need_to_select_fields:
                    _ann[_field] = _ann[_field][_legal_idxs]
                _ann["is_legal"] = is_legal(_ann)
                _image = v2.functional.crop(_image, _i, _j, _h, _w)
                # Resize:
                _h_ratio = h / _h
                _w_ratio = w / _w
                _bbox_ratio = torch.tensor([_w_ratio, _h_ratio] * 2)
                _ann["bbox"] = _ann["bbox"] * _bbox_ratio
                _image = v2.functional.resize(_image, [h, w])
                # Put into the shifted sequence:
                shifted_images.append(_image)
                shifted_annotations.append(_ann)
            # Check if the shifted sequence is legal:
            _is_legals = torch.tensor([_ann["is_legal"] for _ann in shifted_annotations])
            if not _is_legals.all().item():
                return images, annotations, metas
            else:
                if random.random() < 0.5:
                    return shifted_images, shifted_annotations, metas
                else:
                    # Inverse the sequence:
                    shifted_images = shifted_images[::-1]
                    shifted_annotations = shifted_annotations[::-1]
                    metas = metas[::-1]
                    # We need to fix the "is_begin" field:
                    _meta_begins = [meta["is_begin"] for meta in metas]
                    _meta_begins = _meta_begins[::-1]
                    for _ in range(len(metas)):
                        metas[_]["is_begin"] = _meta_begins[_]
                    return shifted_images, shifted_annotations, metas


class MultiStack:
    """
    Stack a sequence of images into a single tensor, (T, C, H, W).
    The result tensor is more suitable for multi-image processing.
    """
    def __init__(self):
        return

    def __call__(self, images, annotations, metas):
        if isinstance(images, list):
            if isinstance(images[0], torch.Tensor):
                images = torch.stack(images, dim=0)
        return images, annotations, metas


class MultiBoxXYWHtoXYXY:
    def __init__(self):
        return

    def __call__(self, images, annotations, metas):
        for _ in range(len(annotations)):
            annotations[_]["bbox"] = box_xywh_to_xyxy(annotations[_]["bbox"])
        return images, annotations, metas


class MultiBoxXYXYtoCXCYWH:
    def __init__(self):
        return

    def __call__(self, images, annotations, metas):
        for _ in range(len(annotations)):
            annotations[_]["bbox"] = box_xyxy_to_cxcywh(annotations[_]["bbox"])
        return images, annotations, metas


class MultiRandomHorizontalFlip:
    def __init__(self, p=0.5, record_flip: bool = False):
        self.p = p
        # DETR_CACHE_DIR: the cached detector outputs are of the unflipped frame; the training loop flips their boxes
        # when ``meta["detr_flip"]`` is set (utils/detr_cache.py). Off by default: no new meta key.
        self.record_flip = record_flip

    def __call__(self, images, annotations, metas):
        # Here, the boxes in annotations are in the format of (x1, y1, x2, y2).
        if torch.rand(1).item() < self.p:
            if isinstance(images, torch.Tensor):
                images = v2.functional.horizontal_flip_image(images)
            elif isinstance(images, list):
                assert isinstance(images[0], Image.Image)
                images = [v2.functional.hflip(_) for _ in images]
            else:
                raise NotImplementedError(f"The input image type {type(images)} is not supported.")
            h, w = get_image_hw(images)
            for annotation in annotations:
                annotation["bbox"] = (
                    annotation["bbox"][:, [2, 1, 0, 3]]
                    * torch.as_tensor([-1, 1, -1, 1])
                    + torch.as_tensor([w, 0, w, 0])
                )
            _rink.apply_aug(metas, _rink.aug_flip)      # rink anchor bookkeeping (no-op when it is off)
            if self.record_flip:
                for meta in metas:
                    meta["detr_flip"] = True
        return images, annotations, metas


class MultiRandomSelect:
    def __init__(self, transform1, transform2, p: float = 0.5):
        self.transform1 = transform1
        self.transform2 = transform2
        self.p = p

    def __call__(self, images, annotations, metas):
        if torch.rand(1).item() < self.p:
            return self.transform1(images, annotations, metas)
        else:
            return self.transform2(images, annotations, metas)


class MultiRandomResize:
    def __init__(self, sizes: list, max_size: int | None = None):
        self.sizes = sizes
        self.max_size = max_size

    def __call__(self, images, annotations, metas):
        new_shorter = random.choice(self.sizes)     # choose the shorter edge length for images

        def get_new_hw(_curr_hw: list, _new_shorter) -> (int, int):
            _curr_h, _curr_w = _curr_hw
            if self.max_size is not None:       # need to restrict the longer side length
                _min_hw, _max_hw = float(min(_curr_h, _curr_w)), float(max(_curr_h, _curr_w))
                if _max_hw / _min_hw * _new_shorter > self.max_size:  # need to restrict the resize size
                    _new_shorter = int(floor(self.max_size * _min_hw / _max_hw))
            # Calculate the new height and width:
            if _curr_w < _curr_h:
                _new_w = _new_shorter
                _new_h = int(round(_new_shorter * _curr_h / _curr_w))
            else:
                _new_h = _new_shorter
                _new_w = int(round(_new_shorter * _curr_w / _curr_h))
            return _new_h, _new_w

        new_hw = get_new_hw(get_image_hw(images), _new_shorter=new_shorter)    # new yx
        scale_ratio_x = new_hw[1] / get_image_hw(images)[1]
        scale_ratio_y = new_hw[0] / get_image_hw(images)[0]
        # Resize images:
        if isinstance(images, torch.Tensor):
            images = v2.functional.resize(images, new_hw)
        elif isinstance(images, list):
            assert isinstance(images[0], Image.Image)
            images = [v2.functional.resize(_, new_hw) for _ in images]
        else:
            raise NotImplementedError(f"The input image type {type(images)} is not supported.")
        # Resize annotations:
        for annotation in annotations:
            annotation["bbox"] = annotation["bbox"] * torch.as_tensor([scale_ratio_x, scale_ratio_y] * 2)
        _rink.apply_aug(metas, _rink.aug_resize, new_hw[1], new_hw[0])
        return images, annotations, metas


class MultiRandomCrop:
    def __init__(self, min_size: int, max_size: int, overflow_bbox: bool):
        self.min_size = min_size
        self.max_size = max_size
        self.overflow_bbox = overflow_bbox

    def __call__(self, images, annotations, metas):
        # Calculate the crop box:
        curr_h, curr_w = get_image_hw(images)
        crop_h = random.randint(self.min_size, min(self.max_size, curr_h))
        crop_w = random.randint(self.min_size, min(self.max_size, curr_w))
        crop_ijhw = T.RandomCrop.get_params(images[0], (crop_h, crop_w))

        # Crop the cropped annotations:
        _annotations = copy.deepcopy(annotations)
        _i, _j, _h, _w = crop_ijhw
        for _annotation in _annotations:
            _annotation["bbox"] = _annotation["bbox"] - torch.tensor([_j, _i, _j, _i])  # (x1,y1,x2,y2) - (j,i,j,i)
            _bbox = _annotation["bbox"].clone()
            _max_wh = torch.tensor([_w, _h])
            # If the crop box is out of the image, we need to adjust the bbox:
            _bbox = torch.min(_bbox.reshape(-1, 2, 2), _max_wh)
            _bbox = _bbox.clamp(min=0)
            # We need to find the legal bbox:
            # _legal_idxs = torch.all(
            #     torch.tensor(_bbox[:, 1, :] > _bbox[:, 0, :]), dim=1
            # )
            _legal_idxs = torch.all(
                _bbox[:, 1, :] > _bbox[:, 0, :], dim=1
            )
            # Reshape to the original format:
            _bbox = _bbox.reshape(-1, 4)
            _need_to_select_fields = ["bbox", "category", "id", "visibility"]
            if self.overflow_bbox is False:
                _annotation["bbox"] = _bbox
            for _field in _need_to_select_fields:
                _annotation[_field] = _annotation[_field][_legal_idxs]
            _annotation["is_legal"] = is_legal(_annotation)

        # Check all annotations' legality:
        _is_legals = torch.tensor([_annotation["is_legal"] for _annotation in _annotations])
        # If all annotations are illegal, we need to return the original images and annotations:
        if not _is_legals.all().item():
            return images, annotations, metas
        else:
            if isinstance(images, torch.Tensor):
                images = v2.functional.crop(images, _i, _j, _h, _w)
            elif isinstance(images, list):
                assert isinstance(images[0], Image.Image)
                images = [v2.functional.crop(_, _i, _j, _h, _w) for _ in images]
            else:
                raise NotImplementedError(f"The input image type {type(images)} is not supported.")
            annotations = _annotations
            _rink.apply_aug(metas, _rink.aug_crop, _i, _j, _h, _w)
            return images, annotations, metas


class MultiColorJitter:
    def __init__(
            self,
            brightness: float = 0.0,
            contrast: float = 0.0,
            saturation: float = 0.0,
            hue: float = 0.0
    ):
        self.color_jitter = v2.ColorJitter(
            brightness=brightness,
            contrast=contrast,
            saturation=saturation,
            hue=hue
        )

    def __call__(self, images, annotations, metas):
        if isinstance(images, torch.Tensor):
            images = self.color_jitter(images)
        elif isinstance(images, list):
            assert isinstance(images[0], Image.Image)
            # Use the same random seed for all frames so jitter is consistent
            # across the sequence. Avoids private torchvision version-specific APIs.
            import random as _rnd
            seed = _rnd.randint(0, 2**32 - 1)
            result = []
            for img in images:
                torch.manual_seed(seed)
                _rnd.seed(seed)
                result.append(self.color_jitter(img))
            images = result
        else:
            raise NotImplementedError(f"The input image type {type(images)} is not supported.")
        return images, annotations, metas


class MultiRandomPhotometricDistort:
    def __init__(self):
        self.ramdom_photometric_distort = v2.RandomPhotometricDistort()

    def __call__(self, images, annotations, metas):
        import random as _rnd
        seed = _rnd.randint(0, 2**32 - 1)
        result = []
        for img in images:
            torch.manual_seed(seed)
            _rnd.seed(seed)
            result.append(self.ramdom_photometric_distort(img))
        images = result
        return images, annotations, metas


class MultiToTensor:
    def __init__(self):
        return

    def __call__(self, images, annotations, metas):
        if isinstance(images, list):
            assert isinstance(images[0], Image.Image)
            images = [v2.functional.to_image(_) for _ in images]
        return images, annotations, metas


class MultiToDtype:
    def __init__(self, dtype: torch.dtype):
        self.dtype = dtype
        return

    def __call__(self, images, annotations, metas):
        if isinstance(images, torch.Tensor):
            images = v2.functional.to_dtype(images, dtype=torch.float32, scale=True)
        elif isinstance(images, list):
            assert isinstance(images[0], torch.Tensor)
            images = [v2.functional.to_dtype(_, dtype=torch.float32, scale=True) for _ in images]
        else:
            raise NotImplementedError(f"The input image type {type(images)} is not supported.")
        return images, annotations, metas


class MultiNormalize:
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, images, annotations, metas):
        # images = images.to(torch.float32).div(255)
        # images = v2.functional.normalize(images, mean=self.mean, std=self.std)
        h, w = images.shape[-2:]
        for annotation in annotations:
            annotation["bbox"] = annotation["bbox"] / torch.tensor([w, h, w, h])
        return images.contiguous(), annotations, metas


class MultiDepthFinalize:
    """SPATIAL_ADAPTER: warp each frame's original-frame depth map onto the augmented image (1/4 resolution) using the
    augmentation record of the rink code, which must still be present (so this runs before MultiRinkFinalize)."""
    def __call__(self, images, annotations, metas):
        from .depth import warp_depth
        for meta in metas:
            if "depth_raw" in meta:
                assert "rink_aug" in meta, "SPATIAL_ADAPTER needs the rink augmentation record (enable the rink data)."
                meta["gt_depth"] = warp_depth(meta.pop("depth_raw"), meta["rink_aug"], meta.pop("depth_orig_wh"))
        return images, annotations, metas


class MultiRinkFinalize:
    """Rink anchor: turn the tracked augmentation (``metas[i]['rink_aug']``) and the frame's image -> rink matrix
    (``metas[i]['rink_H']``) into ``rink_Hn`` (normalised augmented-image coords -> metres), ``rink_flip``."""
    def __call__(self, images, annotations, metas):
        for meta in metas:
            if "rink_aug" in meta:
                _rink.finalize_meta(meta)
        return images, annotations, metas


class MultiNormalizeBoundingBoxes:
    def __init__(self):
        return

    def __call__(self, images, annotations, metas):
        # Only normalize the bounding boxes,
        # the images will be normalized in the training loop (on cuda).
        h, w = images.shape[-2:]
        for annotation in annotations:
            annotation["bbox"] = annotation["bbox"] / torch.tensor([w, h, w, h])
        return images.contiguous(), annotations, metas


# For MOTIP only, biding the ID label:

class GenerateIDLabels:
    def __init__(self, num_id_vocabulary: int, aug_num_groups: int, num_training_ids: int, time_unit: str = "step"):
        self.num_id_vocabulary = num_id_vocabulary
        self.aug_num_groups = aug_num_groups
        self.num_training_ids = num_training_ids
        # TIME_UNIT: "step" = the original MOTIP time index (0..T-1, whatever the sampling interval);
        # "frame" = each frame's offset in sequence frames from the window's first frame, so a gap of k means k frames
        # in training as at inference (the runtime tracker counts one per frame). Needs REL_PE_LENGTH > the window span.
        assert time_unit in ("step", "frame"), f"unknown TIME_UNIT {time_unit!r}"
        self.time_unit = time_unit

    def __call__(self, images, annotations, metas):
        _T = len(images)
        _G = self.aug_num_groups
        # Collect all IDs:
        ids_set = set()
        for annotation in annotations:
            ids_set.update(set(annotation["id"].tolist()))
        _N = len(ids_set)

        # ID anns consist of the following parts:
        # (1): a (_G, _T, _N) tensor, representing the ID labels of each object in each frame.
        # (2): a (_G, _T, _N) tensor, representing the corresponding index of each object in detection annotations.
        # (3): a (_G, _T, _N) tensor, representing the mask of ID labels in each frame.
        # (4): a (_G, _T, _N) tensor, representing the time index of each object.

        ids_list = list(ids_set)
        id_to_idx = {ids_list[_]: _ for _ in range(_N)}     # the idx in the final ID labels
        base_id_masks = torch.ones((_T, _N), dtype=torch.bool)
        base_ann_idxs = - torch.ones((_T, _N), dtype=torch.int64)
        # These "base" ID anns are used to generate the final ID anns, do not directly use them.
        for t in range(_T):
            annotation = annotations[t]
            for i in range(len(annotation["id"])):
                _id = annotation["id"][i].item()
                _ann_idx = i
                _n = id_to_idx[_id]
                # generate the corresponding ID ann:
                base_id_masks[t, _n] = False
                base_ann_idxs[t, _n] = _ann_idx

        # Generate the final ID anns
        # If the number of IDs is larger than `num_id_vocabulary`, we need to randomly select a subset of IDs.
        # Also, if the number of IDs is larger than `num_training_ids`, we need to randomly select a subset of IDs.
        if _N > self.num_id_vocabulary or _N > self.num_training_ids:
            _random_select_idxs = torch.randperm(_N)[:self.num_training_ids if _N > self.num_training_ids else self.num_id_vocabulary]
            base_id_masks = base_id_masks[:, _random_select_idxs]
            base_ann_idxs = base_ann_idxs[:, _random_select_idxs]
            _N = self.num_training_ids if _N > self.num_training_ids else self.num_id_vocabulary
            pass
        # Normal processing:
        id_labels = torch.zeros((_G, _T, _N), dtype=torch.int64)
        id_masks = torch.ones((_G, _T, _N), dtype=torch.bool)
        ann_idxs = - torch.ones((_G, _T, _N), dtype=torch.int64)
        for group in range(_G):
            _random_id_labels = torch.randperm(self.num_id_vocabulary)[:_N]
            _random_id_labels = _random_id_labels[None, ...].repeat(_T, 1)
            # _random_id_labels[base_id_masks] = -1
            id_labels[group] = _random_id_labels.clone()
            id_masks[group] = base_id_masks.clone()
            ann_idxs[group] = base_ann_idxs.clone()
        # Generate the time indexes:
        if self.time_unit == "frame":
            _f = [int(m["frame_idx"]) for m in metas]
            assert all(b > a for a, b in zip(_f, _f[1:])), f"TIME_UNIT frame needs increasing frame indices, got {_f}"
            times = torch.tensor([f - _f[0] for f in _f], dtype=torch.int64)[None, :, None].repeat(_G, 1, _N)
        else:
            times = torch.arange(_T, dtype=torch.int64)[None, :, None].repeat(_G, 1, _N)
        # Check the shapes:
        assert id_labels.shape == id_masks.shape == ann_idxs.shape == times.shape

        # Split the ID anns into each frame:
        id_labels_list = torch.split(id_labels, split_size_or_sections=1, dim=1)    # each item is in (_G, 1, _N)
        id_masks_list = torch.split(id_masks, split_size_or_sections=1, dim=1)      # each item is in (_G, 1, _N)
        ann_idxs_list = torch.split(ann_idxs, split_size_or_sections=1, dim=1)      # each item is in (_G, 1, _N)
        times_list = torch.split(times, split_size_or_sections=1, dim=1)            # each item is in (_G, 1, _N)

        # Update the annotations (put the ID anns into the annotations):
        for t in range(_T):
            annotations[t]["id_labels"] = id_labels_list[t]
            annotations[t]["id_masks"] = id_masks_list[t]
            annotations[t]["ann_idxs"] = ann_idxs_list[t]
            annotations[t]["times"] = times_list[t]
        pass
        return images, annotations, metas


class TurnIntoTrajectoryAndUnknown:
    def __init__(
            self,
            num_id_vocabulary: int,
            aug_trajectory_occlusion_prob: float,
            aug_trajectory_switch_prob: float,
            aug_trajectory_switch_mode: str = "uniform",
            aug_trajectory_switch_sigma: float = 0.5,
            aug_trajectory_contaminate_prob: float = 0.0,
            aug_trajectory_contaminate_max_len: int = 5,
            aug_trajectory_contaminate_iou: float = 0.1,
    ):
        if aug_trajectory_switch_mode not in SWITCH_MODES:
            raise ValueError(
                f"AUG_TRAJECTORY_SWITCH_MODE must be one of {SWITCH_MODES}, not {aug_trajectory_switch_mode!r}."
            )
        self.num_id_vocabulary = num_id_vocabulary
        self.aug_trajectory_occlusion_prob = aug_trajectory_occlusion_prob
        self.aug_trajectory_switch_prob = aug_trajectory_switch_prob
        self.aug_trajectory_switch_mode = aug_trajectory_switch_mode
        self.aug_trajectory_switch_sigma = aug_trajectory_switch_sigma
        # Crossing contamination (default off, see _contaminate): a run of a victim's history tokens built from an
        # overlapping player's detection, as when the visible player's detection takes the hidden player's ID.
        if not 0.0 <= aug_trajectory_contaminate_prob <= 1.0 or int(aug_trajectory_contaminate_max_len) < 1:
            raise ValueError("need 0 <= AUG_TRAJECTORY_CONTAMINATE_PROB <= 1 and AUG_TRAJECTORY_CONTAMINATE_MAX_LEN >= 1")
        self.aug_trajectory_contaminate_prob = float(aug_trajectory_contaminate_prob)
        self.aug_trajectory_contaminate_max_len = int(aug_trajectory_contaminate_max_len)
        self.aug_trajectory_contaminate_iou = float(aug_trajectory_contaminate_iou)
        return

    def __call__(self, images, annotations, metas):
        id_labels = torch.cat([annotation["id_labels"] for annotation in annotations], dim=1)
        id_masks = torch.cat([annotation["id_masks"] for annotation in annotations], dim=1)
        ann_idxs = torch.cat([annotation["ann_idxs"] for annotation in annotations], dim=1)
        times = torch.cat([annotation["times"] for annotation in annotations], dim=1)
        _G, _T, _N = id_labels.shape
        # Del these fields from the annotations:
        for t in range(_T):
            del annotations[t]["id_labels"]
            del annotations[t]["id_masks"]
            del annotations[t]["ann_idxs"]
            del annotations[t]["times"]

        # Copy the ID anns to "trajectory_" and "unknown_":
        trajectory_id_labels = id_labels.clone()
        trajectory_id_masks = id_masks.clone()
        trajectory_ann_idxs = ann_idxs.clone()
        trajectory_times = times.clone()
        unknown_id_labels = id_labels.clone()
        unknown_id_masks = id_masks.clone()
        unknown_ann_idxs = ann_idxs.clone()
        unknown_times = times.clone()

        if self.aug_trajectory_occlusion_prob > 0.0:
            # Make trajectory occlusion:
            # 1. Turn the shape into (_G * _N, _T):
            trajectory_id_masks = einops.rearrange(trajectory_id_masks, "G T N -> (G N) T")
            unknown_id_masks = einops.rearrange(unknown_id_masks, "G T N -> (G N) T")
            # 2. Generate the occlusion mask:
            trajectory_occlusion_masks = torch.zeros_like(trajectory_id_masks, dtype=torch.bool)
            unknown_occlusion_masks = torch.zeros_like(unknown_id_masks, dtype=torch.bool)
            for i in range(_G * _N):
                if random.random() < self.aug_trajectory_occlusion_prob:
                    begin_idx = random.randint(0, _T - 1)
                    _max_T = _T - 1 - begin_idx
                    end_idx = begin_idx + math.ceil(_max_T * random.random())
                    trajectory_occlusion_masks[i, begin_idx:end_idx] = True
                    unknown_occlusion_masks[i, begin_idx:end_idx] = True
            # Currently, we do not check the legality of the occlusion mask.
            # However, we did it in the previous version.
            # 3. Apply the occlusion mask:
            trajectory_id_masks = trajectory_id_masks | trajectory_occlusion_masks
            unknown_id_masks = unknown_id_masks | unknown_occlusion_masks
            # 4. Turn the shape back:
            trajectory_id_masks = einops.rearrange(trajectory_id_masks, "(G N) T -> G T N", G=_G, N=_N)
            unknown_id_masks = einops.rearrange(unknown_id_masks, "(G N) T -> G T N", G=_G, N=_N)

        if self.aug_trajectory_switch_prob > 0.0 and self.aug_trajectory_switch_mode == "spatial":
            # MOTIP2 Spatial ID Switches (see _spatial_switch):
            trajectory_ann_idxs, trajectory_id_masks = self._spatial_switch(
                annotations, trajectory_ann_idxs, trajectory_id_masks,
            )
        elif self.aug_trajectory_switch_prob > 0.0:
            # Make trajectory switch:
            # 1. Turn the shape into (_G * _T, _N):
            trajectory_id_labels = einops.rearrange(trajectory_id_labels, "G T N -> (G T) N")
            trajectory_id_masks = einops.rearrange(trajectory_id_masks, "G T N -> (G T) N")
            trajectory_ann_idxs = einops.rearrange(trajectory_ann_idxs, "G T N -> (G T) N")
            # 2. Switch for each frame:
            #    (switching the ID labels is the same as switching the ann_idxs and masks)
            for g_t in range(_G * _T):
                switch_p = torch.ones((_N, )) * self.aug_trajectory_switch_prob
                switch_map = torch.bernoulli(switch_p)
                switch_idxs = torch.nonzero(switch_map)[:, 0]
                if len(switch_idxs) > 1:    # make sure can be switched
                    shuffled_switch_idxs = switch_idxs[torch.randperm(len(switch_idxs))]
                    # Do switch:
                    trajectory_ann_idxs[g_t, switch_idxs] = trajectory_ann_idxs[g_t, shuffled_switch_idxs]
                    trajectory_id_masks[g_t, switch_idxs] = trajectory_id_masks[g_t, shuffled_switch_idxs]
                    pass
                pass
            # 3. Turn the shape back:
            trajectory_id_labels = einops.rearrange(trajectory_id_labels, "(G T) N -> G T N", G=_G, T=_T)
            trajectory_id_masks = einops.rearrange(trajectory_id_masks, "(G T) N -> G T N", G=_G, T=_T)
            trajectory_ann_idxs = einops.rearrange(trajectory_ann_idxs, "(G T) N -> G T N", G=_G, T=_T)
            pass

        if self.aug_trajectory_contaminate_prob > 0.0:
            trajectory_ann_idxs, trajectory_id_masks = self._contaminate(
                annotations, trajectory_ann_idxs, trajectory_id_masks,
            )

        # Check all ID labels are legal:
        assert torch.all(trajectory_id_labels >= 0)
        assert torch.all(unknown_id_labels >= 0)

        # Add "newborn" ID label to unknown ID labels for supervision:
        # 1. Turn the shape into (_G * _N, _T):
        trajectory_id_labels = einops.rearrange(trajectory_id_labels, "G T N -> (G N) T")
        trajectory_id_masks = einops.rearrange(trajectory_id_masks, "G T N -> (G N) T")
        unknown_id_labels = einops.rearrange(unknown_id_labels, "G T N -> (G N) T")
        unknown_id_masks = einops.rearrange(unknown_id_masks, "G T N -> (G N) T")
        # 2. Calculate the already_born masks:
        already_born_masks = torch.cumsum(~trajectory_id_masks, dim=1)
        already_born_masks = already_born_masks > 0
        # 3. Generate the newborn ID labels:
        newborn_id_label_masks = ~ torch.cat(
            [
                torch.zeros((_G * _N, 1), dtype=torch.bool),
                already_born_masks[:, :-1]
            ],
            dim=-1
        )
        unknown_id_labels[newborn_id_label_masks] = self.num_id_vocabulary
        # 4. Turn the shape back:
        trajectory_id_labels = einops.rearrange(trajectory_id_labels, "(G N) T -> G T N", G=_G, N=_N)
        trajectory_id_masks = einops.rearrange(trajectory_id_masks, "(G N) T -> G T N", G=_G, N=_N)
        unknown_id_labels = einops.rearrange(unknown_id_labels, "(G N) T -> G T N", G=_G, N=_N)
        unknown_id_masks = einops.rearrange(unknown_id_masks, "(G N) T -> G T N", G=_G, N=_N)

        # Update the annotations:
        for t in range(_T):
            annotations[t]["trajectory_id_labels"] = trajectory_id_labels[:, t:t+1, :]
            annotations[t]["trajectory_id_masks"] = trajectory_id_masks[:, t:t+1, :]
            annotations[t]["trajectory_ann_idxs"] = trajectory_ann_idxs[:, t:t+1, :]
            annotations[t]["trajectory_times"] = trajectory_times[:, t:t+1, :]
            annotations[t]["unknown_id_labels"] = unknown_id_labels[:, t:t+1, :]
            annotations[t]["unknown_id_masks"] = unknown_id_masks[:, t:t+1, :]
            annotations[t]["unknown_ann_idxs"] = unknown_ann_idxs[:, t:t+1, :]
            annotations[t]["unknown_times"] = unknown_times[:, t:t+1, :]

        return images, annotations, metas

    def _spatial_switch(self, annotations, ann_idxs, id_masks):
        """MOTIP2 Spatial ID Switches: ID confusion between objects that are close in the image.

        In every (group, frame), each visible object is selected with probability
        ``aug_trajectory_switch_prob``; the selected objects are then permuted among themselves by Hungarian
        matching on ``GIoU(box_i, box_j) + N(0, sigma^2)`` (maximised), so an object mostly keeps its own
        detection or trades it with an overlapping one. As in the uniform branch, switching means permuting
        the ``ann_idxs`` (which detection a slot's trajectory token is built from) and the ``id_masks``
        between the selected slots. Only visible slots are selected, so the masks do not change here.

        Args:
            ann_idxs, id_masks: the trajectory ones, (G, T, N).
        Returns:
            The new ``(ann_idxs, id_masks)``; the inputs are not modified.
        """
        ann_idxs, id_masks = ann_idxs.clone(), id_masks.clone()
        src_ann_idxs, src_id_masks = ann_idxs.clone(), id_masks.clone()
        _G, _T, _N = ann_idxs.shape
        for t in range(_T):
            boxes = box_cxcywh_to_xyxy(annotations[t]["bbox"].float())
            for g in range(_G):
                visible = (~src_id_masks[g, t]) & (src_ann_idxs[g, t] >= 0)
                selected = visible & (torch.rand(_N) < self.aug_trajectory_switch_prob)
                slots = torch.nonzero(selected)[:, 0]
                if len(slots) < 2:      # nothing to switch with
                    continue
                src = src_ann_idxs[g, t, slots]
                _boxes = boxes[src]
                affinity = pairwise_giou(_boxes, _boxes) \
                    + self.aug_trajectory_switch_sigma * torch.randn(len(slots), len(slots))
                rows, cols = linear_sum_assignment(-affinity.numpy())
                rows, cols = torch.as_tensor(rows), torch.as_tensor(cols)
                ann_idxs[g, t, slots[rows]] = src_ann_idxs[g, t, slots[cols]]
                id_masks[g, t, slots[rows]] = src_id_masks[g, t, slots[cols]]
        return ann_idxs, id_masks

    def _contaminate(self, annotations, ann_idxs, id_masks):
        """Crossing contamination of the history (the realistic version of an ID switch at a crossing).

        Per group, with probability ``aug_trajectory_contaminate_prob``: pick a random (frame t0, players a, b) with both
        visible at t0, both seen at an earlier frame of the window, and box IoU > ``aug_trajectory_contaminate_iou``;
        for d ~ U{1..max_len} frames from t0 (while both stay visible) the victim b's trajectory token is built from a's
        detection, and a's own token is (p 0.5) missing ("steal": the visible player's detection took the hidden
        player's ID), (p 0.3) b's detection ("swap" of the two for d frames) or (p 0.2) kept ("duplicate"). Only the
        trajectory side changes: the unknown tokens and their labels stay the ground truth, so the decoder learns to
        label the right player even when the latest tokens of his track are another player's.
        Returns the new ``(ann_idxs, id_masks)``; the inputs are not modified."""
        ann_idxs, id_masks = ann_idxs.clone(), id_masks.clone()
        src_ann, src_masks = ann_idxs.clone(), id_masks.clone()
        _G, _T, _N = ann_idxs.shape
        boxes = [box_cxcywh_to_xyxy(annotations[t]["bbox"].float()) for t in range(_T)]
        for g in range(_G):
            if random.random() >= self.aug_trajectory_contaminate_prob:
                continue
            visible = (~src_masks[g]) & (src_ann[g] >= 0)                       # (T, N)
            seen_before = torch.cumsum(visible.int(), dim=0) - visible.int() > 0  # seen at an earlier frame
            cands = []
            for t in range(1, _T):
                slots = torch.nonzero(visible[t] & seen_before[t])[:, 0]
                if len(slots) < 2:
                    continue
                b = boxes[t][src_ann[g, t, slots]]
                iou = box_iou_matrix(b, b)
                ii, jj = torch.nonzero(torch.triu(iou > self.aug_trajectory_contaminate_iou, diagonal=1), as_tuple=True)
                cands += [(t, int(slots[i]), int(slots[j])) for i, j in zip(ii.tolist(), jj.tolist())]
            if not cands:
                continue
            t0, a, b = cands[random.randrange(len(cands))]
            if random.random() < 0.5:
                a, b = b, a                                                    # b = the victim
            d = random.randint(1, self.aug_trajectory_contaminate_max_len)
            r = random.random()
            mode = "steal" if r < 0.5 else ("swap" if r < 0.8 else "duplicate")
            for t in range(t0, min(_T, t0 + d)):
                if not (visible[t, a] and visible[t, b]):
                    break
                ann_idxs[g, t, b] = src_ann[g, t, a]
                if mode == "steal":
                    id_masks[g, t, a] = True
                elif mode == "swap":
                    ann_idxs[g, t, a] = src_ann[g, t, b]
        return ann_idxs, id_masks


def box_iou_matrix(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """(n, 4) x (m, 4) xyxy -> (n, m) IoU."""
    lt = torch.maximum(a[:, None, :2], b[None, :, :2])
    rb = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[:, 2] - a[:, 0]).clamp(min=0) * (a[:, 3] - a[:, 1]).clamp(min=0)
    area_b = (b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0)
    return inter / (area_a[:, None] + area_b[None, :] - inter).clamp(min=1e-8)


def build_cached_transforms(config: dict):
    """Transforms for ``DETR_CACHE_DIR`` training: the detector outputs are cached for the original frame, so the only
    image-space augmentation that can still be applied is the horizontal flip (``DETR_CACHE_FLIP``, on its boxes); the
    images are tiny placeholders (see JointDataset). Resize / crop / colour jitter are dropped: the normalised boxes do not
    change under an aspect-preserving resize, and a crop or a colour change would need a detector forward."""
    _rink_finalize = [MultiRinkFinalize()] if _rink.needs_rink_data(config) else []
    return MultiCompose([
        MultiBoxXYWHtoXYXY(),
        MultiStack(),
        MultiRandomHorizontalFlip(p=0.5 if config.get("DETR_CACHE_FLIP", False) else 0.0, record_flip=True),
        MultiBoxXYXYtoCXCYWH(),
        MultiToTensor(),
        MultiStack(),
        MultiNormalizeBoundingBoxes(),
        *_rink_finalize,
        GenerateIDLabels(
            num_id_vocabulary=config["NUM_ID_VOCABULARY"],
            aug_num_groups=config["AUG_NUM_GROUPS"],
            num_training_ids=config.get("NUM_TRAINING_IDS", config["NUM_ID_VOCABULARY"]),
            time_unit=config.get("TIME_UNIT", "step"),
        ),
        TurnIntoTrajectoryAndUnknown(
            num_id_vocabulary=config["NUM_ID_VOCABULARY"],
            aug_trajectory_occlusion_prob=config["AUG_TRAJECTORY_OCCLUSION_PROB"],
            aug_trajectory_switch_prob=config["AUG_TRAJECTORY_SWITCH_PROB"],
            aug_trajectory_switch_mode=config.get("AUG_TRAJECTORY_SWITCH_MODE", "uniform"),
            aug_trajectory_switch_sigma=config.get("AUG_TRAJECTORY_SWITCH_SIGMA", 0.5),
            aug_trajectory_contaminate_prob=config.get("AUG_TRAJECTORY_CONTAMINATE_PROB", 0.0),
            aug_trajectory_contaminate_max_len=config.get("AUG_TRAJECTORY_CONTAMINATE_MAX_LEN", 5),
            aug_trajectory_contaminate_iou=config.get("AUG_TRAJECTORY_CONTAMINATE_IOU", 0.1),
        ),
    ])


def build_transforms(config: dict):
    if config.get("DETR_CACHE_DIR"):
        return build_cached_transforms(config)
    # mean = [0.485, 0.456, 0.406]
    # std = [0.229, 0.224, 0.225]
    _rink_finalize = [MultiRinkFinalize()] if _rink.needs_rink_data(config) else []
    return MultiCompose([
        MultiBoxXYWHtoXYXY(),
        MultiSimulate(max_shift_ratio=config["AUG_MAX_SHIFT_RATIO"], overflow_bbox=config["AUG_OVERFLOW_BBOX"]),
        MultiStack(),
        MultiRandomHorizontalFlip(p=0.5),
        MultiRandomSelect(
            MultiRandomResize(sizes=config["AUG_RESIZE_SCALES"], max_size=config["AUG_MAX_SIZE"]),
            MultiCompose([
                MultiRandomResize(sizes=config["AUG_RANDOM_RESIZE"]),
                MultiRandomCrop(
                    min_size=config["AUG_RANDOM_CROP_MIN"],
                    max_size=config["AUG_RANDOM_CROP_MAX"],
                    overflow_bbox=config["AUG_OVERFLOW_BBOX"]
                ),
                MultiRandomResize(sizes=config["AUG_RESIZE_SCALES"], max_size=config["AUG_MAX_SIZE"])
            ])
        ),
        MultiBoxXYXYtoCXCYWH(),
        MultiColorJitter(
            brightness=config["AUG_BRIGHTNESS"],
            contrast=config["AUG_CONTRAST"],
            saturation=config["AUG_SATURATION"],
            hue=config["AUG_HUE"],
        ) if not config["AUG_COLOR_JITTER_V2"] else MultiRandomPhotometricDistort(),
        MultiToTensor(),
        MultiStack(),
        # MultiToDtype(torch.float32),
        # MultiNormalize(mean=mean, std=std),
        MultiNormalizeBoundingBoxes(),
        *([MultiDepthFinalize()] if config.get("SPATIAL_ADAPTER", False) else []),
        *_rink_finalize,
        # For MOTIP, biding ID labels:
        GenerateIDLabels(
            num_id_vocabulary=config["NUM_ID_VOCABULARY"],
            aug_num_groups=config["AUG_NUM_GROUPS"],
            num_training_ids=config.get("NUM_TRAINING_IDS", config["NUM_ID_VOCABULARY"]),
            time_unit=config.get("TIME_UNIT", "step"),
        ),
        TurnIntoTrajectoryAndUnknown(
            num_id_vocabulary=config["NUM_ID_VOCABULARY"],
            aug_trajectory_occlusion_prob=config["AUG_TRAJECTORY_OCCLUSION_PROB"],
            aug_trajectory_switch_prob=config["AUG_TRAJECTORY_SWITCH_PROB"],
            aug_trajectory_switch_mode=config.get("AUG_TRAJECTORY_SWITCH_MODE", "uniform"),
            aug_trajectory_switch_sigma=config.get("AUG_TRAJECTORY_SWITCH_SIGMA", 0.5),
            aug_trajectory_contaminate_prob=config.get("AUG_TRAJECTORY_CONTAMINATE_PROB", 0.0),
            aug_trajectory_contaminate_max_len=config.get("AUG_TRAJECTORY_CONTAMINATE_MAX_LEN", 5),
            aug_trajectory_contaminate_iou=config.get("AUG_TRAJECTORY_CONTAMINATE_IOU", 0.1),
        ),
    ])


def get_image_hw(image: torch.Tensor | list | Image.Image):
    if isinstance(image, torch.Tensor):
        return image.shape[-2], image.shape[-1]
    elif isinstance(image, list):
        return get_image_hw(image[0])
    elif isinstance(image, Image.Image):
        return image.height, image.width
    else:
        raise NotImplementedError("The input image type is not supported.")
