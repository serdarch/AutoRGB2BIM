from .schema import REGISTRY, decode_mask
from .reconstruction import TARGET_LABELS

"""Optional, lazy model providers. Each callable is invoked only for an uncached input."""

import os
from functools import partial
from pathlib import Path
import numpy as np
from PIL import Image

_DINO_ACTIVE = {}


def dinov3_provider(task):
    if task not in {"mask", "prediction"}:
        raise ValueError(task)

    def infer(rgb):
        import torch
        import torch.nn.functional as F
        from torchvision.transforms import v2

        if not torch.cuda.is_available():
            raise RuntimeError(
                "The optional ViT-7B/16 heads require a suitable CUDA runtime"
            )
        weights_var = {"mask": "DINO_SEGMENTOR", "prediction": "DINO_DEPTHER"}[task]
        keys = ["DINO_REPO", "DINO_BACKBONE", weights_var]
        if any(not os.environ.get(key) for key in keys):
            raise ValueError("Supply your own " + ", ".join(keys))
        if _DINO_ACTIVE.get("owner") is not infer:
            old = _DINO_ACTIVE.pop("model", None)
            if old is not None:
                del old
                torch.cuda.empty_cache()
            import sys

            repo = str(Path(os.environ["DINO_REPO"]).expanduser().resolve())
            if repo not in sys.path:
                sys.path.insert(0, repo)
            hub = {"mask": "dinov3_vit7b16_ms", "prediction": "dinov3_vit7b16_dd"}[task]
            _DINO_ACTIVE["model"] = (
                torch.hub.load(
                    repo,
                    hub,
                    source="local",
                    weights=os.environ[weights_var],
                    backbone_weights=os.environ["DINO_BACKBONE"],
                )
                .eval()
                .to("cuda")
            )
            _DINO_ACTIVE["owner"] = infer
        model = _DINO_ACTIVE["model"]
        h, w = rgb.shape[:2]
        size = 896 if task == "mask" else 1024
        # Preserve field of view. Align both dimensions to the ViT patch grid.
        scale = size / min(h, w)
        shape = [max(16, round(d * scale / 16) * 16) for d in [h, w]]
        transform = v2.Compose(
            [
                v2.ToImage(),
                v2.Resize(shape, antialias=True),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
            ]
        )
        x = transform(Image.fromarray(rgb))[None].to("cuda")
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
            if task == "mask":
                from dinov3.eval.segmentation.inference import make_inference

                scores = make_inference(
                    x,
                    model,
                    inference_mode="slide",
                    decoder_head_type="m2f",
                    rescale_to=(h, w),
                    n_output_channels=150,
                    crop_size=(896, 896),
                    stride=(448, 448),
                    output_activation=partial(torch.nn.functional.softmax, dim=1),
                )
                return decode_mask(scores.argmax(1)[0].cpu().numpy(), "ade20k-id")
            depth = model(x).float()
            depth = depth.reshape(1, 1, *depth.shape[-2:])
            return (
                F.interpolate(depth, (h, w), mode="bilinear", align_corners=False)[0, 0]
                .cpu()
                .numpy()
            )

    return infer


def clip_provider(taxonomy="scannetv2"):
    """Compatibility class-ID route. Palette evidence on original colours is available through clip_crop_scorer."""
    if taxonomy + "_name" not in REGISTRY[0]:
        raise ValueError("Unknown taxonomy")

    def mapping(rgb, mask):
        return {int(i): int(i) for i in np.unique(mask)}

    return mapping


def clip_crop_scorer(taxonomy="scannetv2"):
    """Original crop-level cosine scores, with the published taxonomy prompts and softmax scale."""

    labels = TARGET_LABELS[taxonomy]

    def score_crop(crop):
        import torch
        import open_clip

        device = "cuda" if torch.cuda.is_available() else "cpu"
        if not hasattr(score_crop, "model"):
            model, _, preprocess = open_clip.create_model_and_transforms(
                "ViT-L-14", pretrained=os.environ.get("CLIP_WEIGHTS", "openai")
            )
            score_crop.model, score_crop.preprocess = (
                model.to(device).eval(),
                preprocess,
            )
            tokens = open_clip.get_tokenizer("ViT-L-14")(
                [f"an indoor scene object: {label}" for label in labels]
            )
            with torch.inference_mode():
                score_crop.text = torch.nn.functional.normalize(
                    score_crop.model.encode_text(tokens.to(device)), dim=-1
                )
        with torch.inference_mode():
            feature = score_crop.model.encode_image(
                score_crop.preprocess(Image.fromarray(crop))[None].to(device)
            )
            scores = (
                100.0
                * torch.nn.functional.normalize(feature, dim=-1)
                @ score_crop.text.T
            ).softmax(dim=-1)[0]
            i = int(scores.argmax())
            return labels[i], float(scores[i])

    return score_crop
