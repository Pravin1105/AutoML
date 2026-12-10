import hashlib
import io
from typing import Any, Dict, List, Optional, Tuple

from imblearn.base import BaseSampler
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter

from app.ml.cleaners import PreprocessingValidationError, assert_no_missing_target
from app.ml.image_dataset import _to_grayscale

_BENIGN_IMAGE_OPS = {"image_brightness_contrast", "image_gaussian_noise", "image_blur"}
_POTENTIALLY_LABEL_CHANGING_OPS = {"image_flip", "image_rotate", "image_affine", "image_crop_pad"}


def validate_image_label_preservation(
    ops: List[Dict[str, Any]],
    *,
    label_preservation_policy: Optional[str],
    justification: Optional[str],
) -> None:
    """Enforce explicit label-preservation policy before allowing potentially label-altering image transforms."""
    risky_reasons: List[str] = []
    for item in ops:
        op = str(item.get("operation") or item.get("name") or "")
        params = dict(item.get("params") or {})
        if op == "image_flip" and (params.get("horizontal", True) or params.get("vertical", False)):
            risky_reasons.append("horizontal/vertical flip")
        elif op == "image_rotate" and float(params.get("max_degrees", 15.0)) > 15.0:
            risky_reasons.append(f"rotation {params.get('max_degrees')}deg > 15deg")
        elif op == "image_affine" and (
            float(params.get("max_shear", 0.15)) > 0.12 or float(params.get("max_degrees", 15.0)) > 15.0
        ):
            risky_reasons.append("non-trivial affine warp")
        elif op == "image_crop_pad" and float(params.get("crop_ratio", 0.15)) > 0.25:
            risky_reasons.append(f"aggressive crop_ratio={params.get('crop_ratio')}")

    if not label_preservation_policy:
        raise PreprocessingValidationError(
            "Image augmentation requires an explicit 'label_preservation_policy' ('strict_invariant', 'small_perturbation_only', or 'domain_verified')."
        )
    if label_preservation_policy not in ("strict_invariant", "small_perturbation_only", "domain_verified"):
        raise PreprocessingValidationError(
            f"Invalid label_preservation_policy '{label_preservation_policy}'."
        )
    if risky_reasons:
        if label_preservation_policy != "domain_verified" or not (justification and justification.strip()):
            raise PreprocessingValidationError(
                f"Potentially label-changing image augmentation ({', '.join(risky_reasons)}) requires "
                "label_preservation_policy='domain_verified' and a documented justification."
            )


def augment_image_buffer(
    image_bytes: bytes,
    *,
    operations: List[Dict[str, Any]],
    source_image_id: str,
    target_label: Any,
    label_preservation_policy: str = "small_perturbation_only",
    justification: Optional[str] = None,
    random_seed: int = 42,
) -> Tuple[bytes, Dict[str, Any]]:
    """Apply configurable, seed-reproducible generic augmentations to a raw image without touching the source."""
    validate_image_label_preservation(
        operations,
        label_preservation_policy=label_preservation_policy,
        justification=justification,
    )
    rng = np.random.RandomState(int(random_seed))

    with Image.open(io.BytesIO(image_bytes)) as src:
        img = src.convert("RGB")

    w, h = img.size
    arr_bg = np.asarray(img, dtype=np.uint8)
    border_r = int(np.median(np.concatenate([arr_bg[0, :, 0], arr_bg[-1, :, 0]])))
    border_g = int(np.median(np.concatenate([arr_bg[0, :, 1], arr_bg[-1, :, 1]])))
    border_b = int(np.median(np.concatenate([arr_bg[0, :, 2], arr_bg[-1, :, 2]])))
    bg_rgb = (border_r, border_g, border_b)

    applied_ops: List[Dict[str, Any]] = []
    for item in operations:
        op = str(item.get("operation") or item.get("name") or "")
        p = dict(item.get("params") or {})
        prob = float(p.get("probability", 1.0))
        if rng.random() > prob:
            continue
        intensity = float(p.get("intensity", 1.0))

        if op == "image_rotate":
            max_deg = min(180.0, float(p.get("max_degrees", 10.0)) * intensity)
            deg = float(rng.uniform(-max_deg, max_deg))
            img = img.rotate(deg, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=bg_rgb)
            applied_ops.append({"operation": op, "degrees": round(deg, 3)})

        elif op == "image_translate":
            max_shift = min(0.4, float(p.get("max_shift_ratio", 0.08)) * intensity)
            dx = float(rng.uniform(-max_shift, max_shift)) * w
            dy = float(rng.uniform(-max_shift, max_shift)) * h
            img = img.transform(
                (w, h),
                Image.Transform.AFFINE,
                (1.0, 0.0, dx, 0.0, 1.0, dy),
                resample=Image.Resampling.BILINEAR,
                fillcolor=bg_rgb,
            )
            applied_ops.append({"operation": op, "dx_px": round(dx, 2), "dy_px": round(dy, 2)})

        elif op == "image_scale":
            lo = max(0.5, float(p.get("scale_min", 0.90)))
            hi = min(1.5, float(p.get("scale_max", 1.10)))
            scale = float(rng.uniform(lo, hi))
            nw, nh = max(2, int(round(w * scale))), max(2, int(round(h * scale)))
            scaled = img.resize((nw, nh), Image.Resampling.BILINEAR)
            canvas = Image.new("RGB", (w, h), bg_rgb)
            if scale >= 1.0:
                x0, y0 = (nw - w) // 2, (nh - h) // 2
                canvas = scaled.crop((x0, y0, x0 + w, y0 + h))
            else:
                canvas.paste(scaled, ((w - nw) // 2, (h - nh) // 2))
            img = canvas
            applied_ops.append({"operation": op, "scale": round(scale, 4)})

        elif op == "image_flip":
            do_h = bool(p.get("horizontal", True))
            do_v = bool(p.get("vertical", False))
            if do_h:
                img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if do_v:
                img = img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            applied_ops.append({"operation": op, "horizontal": do_h, "vertical": do_v})

        elif op == "image_crop_pad":
            crop_ratio = min(0.45, float(p.get("crop_ratio", 0.10)) * intensity)
            cw = max(2, int(round(w * (1.0 - crop_ratio))))
            ch = max(2, int(round(h * (1.0 - crop_ratio))))
            x0 = int(rng.randint(0, max(1, w - cw + 1)))
            y0 = int(rng.randint(0, max(1, h - ch + 1)))
            cropped = img.crop((x0, y0, x0 + cw, y0 + ch))
            canvas = Image.new("RGB", (w, h), bg_rgb)
            canvas.paste(cropped, ((w - cw) // 2, (h - ch) // 2))
            img = canvas
            applied_ops.append({"operation": op, "crop_ratio": round(crop_ratio, 4)})

        elif op == "image_brightness_contrast":
            b_delta = min(0.5, float(p.get("brightness_delta", 0.12)) * intensity)
            c_delta = min(0.5, float(p.get("contrast_delta", 0.12)) * intensity)
            bf = float(rng.uniform(max(0.2, 1.0 - b_delta), 1.0 + b_delta))
            cf = float(rng.uniform(max(0.2, 1.0 - c_delta), 1.0 + c_delta))
            img = ImageEnhance.Brightness(img).enhance(bf)
            img = ImageEnhance.Contrast(img).enhance(cf)
            applied_ops.append({"operation": op, "brightness": round(bf, 4), "contrast": round(cf, 4)})

        elif op == "image_gaussian_noise":
            sigma = min(0.25, float(p.get("noise_sigma", 0.03)) * intensity)
            arr_f = np.asarray(img, dtype=np.float32) / 255.0
            arr_f = np.clip(arr_f + rng.normal(0.0, sigma, size=arr_f.shape).astype(np.float32), 0.0, 1.0)
            img = Image.fromarray(np.round(arr_f * 255.0).astype(np.uint8))
            applied_ops.append({"operation": op, "sigma": round(sigma, 4)})

        elif op == "image_blur":
            radius = max(0.1, min(3.0, float(p.get("max_radius", 0.8)) * float(rng.uniform(0.3, intensity))))
            img = img.filter(ImageFilter.GaussianBlur(radius=radius))
            applied_ops.append({"operation": op, "radius": round(radius, 4)})

        elif op == "image_affine":
            max_shear = min(0.35, float(p.get("max_shear", 0.10)) * intensity)
            sx = float(rng.uniform(-max_shear, max_shear))
            sy = float(rng.uniform(-max_shear, max_shear))
            img = img.transform(
                (w, h),
                Image.Transform.AFFINE,
                (1.0, sx, 0.0, sy, 1.0, 0.0),
                resample=Image.Resampling.BILINEAR,
                fillcolor=bg_rgb,
            )
            applied_ops.append({"operation": op, "shear_x": round(sx, 4), "shear_y": round(sy, 4)})

        else:
            raise PreprocessingValidationError(f"Unsupported image augmentation operation '{op}'.")

    out_buf = io.BytesIO()
    img.save(out_buf, format="PNG")
    out_bytes = out_buf.getvalue()
    lineage_rec = {
        "source_image_id": source_image_id,
        "source_hash": hashlib.sha256(image_bytes).hexdigest()[:16],
        "augmented_hash": hashlib.sha256(out_bytes).hexdigest()[:16],
        "target_label": str(target_label),
        "seed": int(random_seed),
        "label_preservation_policy": label_preservation_policy,
        "applied_operations": applied_ops,
    }
    return out_bytes, lineage_rec


class ImageFeatureAugmenterSampler(BaseSampler):
    """Training-only imblearn sampler applying label-policy-checked generic perturbations over extracted image features."""

    _sampling_type = "bypass"

    def __init__(
        self,
        operations: Optional[List[Dict[str, Any]]] = None,
        *,
        task_type: str = "classification",
        label_preservation_policy: str = "small_perturbation_only",
        justification: Optional[str] = None,
        max_augmentation_ratio: float = 2.0,
        max_generated_samples: int = 2000,
        random_state: int = 42,
        sampling_strategy: Any = "auto",
    ) -> None:
        super().__init__(sampling_strategy=sampling_strategy)
        self.operations = operations or [{"operation": "image_brightness_contrast", "params": {"brightness_delta": 0.1}}]
        self.task_type = task_type
        self.label_preservation_policy = label_preservation_policy
        self.justification = justification
        self.max_augmentation_ratio = max_augmentation_ratio
        self.max_generated_samples = max_generated_samples
        self.random_state = random_state

    def fit(self, X: Any, y: Any):  # noqa: N803
        return self

    def fit_resample(self, X: Any, y: Any):  # noqa: N803
        return self._fit_resample(X, y)

    def _fit_resample(self, X: Any, y: Any):  # noqa: N803
        if self.task_type != "classification":
            raise PreprocessingValidationError("Image feature augmentation is only supported for classification tasks.")
        assert_no_missing_target(y)
        validate_image_label_preservation(
            self.operations,
            label_preservation_policy=self.label_preservation_policy,
            justification=self.justification,
        )

        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        y_arr = np.asarray(y)
        grid_cols = sorted(
            [c for c in df.columns if str(c).startswith("grid_") and str(c)[5:].isdigit()],
            key=lambda c: int(str(c)[5:]),
        )
        grid_size = int(round(np.sqrt(len(grid_cols)))) if grid_cols else 0
        if not grid_cols or grid_size * grid_size != len(grid_cols) or grid_size < 8:
            raise PreprocessingValidationError(
                "Image feature augmentation requires extracted square 'grid_*' pixel columns."
            )

        rng = np.random.RandomState(int(self.random_state))
        n_orig = len(df)
        max_add = min(
            int(self.max_generated_samples),
            max(0, int(np.floor((float(self.max_augmentation_ratio) - 1.0) * n_orig))),
        )
        if max_add == 0 or n_orig == 0:
            self.lineage_ = [
                {"output_row_id": i, "source_row_id": i, "is_synthetic": False, "operation": "original", "seed": self.random_state}
                for i in range(n_orig)
            ]
            self.synthetic_constraint_violations_ = 0
            return df, y_arr

        chosen = rng.choice(n_orig, size=max_add, replace=True)
        synth_rows: List[Dict[str, Any]] = []
        lineage: List[Dict[str, Any]] = [
            {"output_row_id": i, "source_row_id": i, "is_synthetic": False, "operation": "original", "seed": self.random_state}
            for i in range(n_orig)
        ]

        grid_mat = df[grid_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        for idx_out, src_idx in enumerate(chosen):
            row_dict = df.iloc[int(src_idx)].to_dict()
            patch_u8 = np.clip(np.round(grid_mat[int(src_idx)].reshape(grid_size, grid_size) * 255.0), 0, 255).astype(np.uint8)
            in_buf = io.BytesIO()
            Image.fromarray(patch_u8, mode="L").convert("RGB").save(in_buf, format="PNG")
            aug_png, _ = augment_image_buffer(
                in_buf.getvalue(),
                operations=self.operations,
                source_image_id=f"row_{int(src_idx)}",
                target_label=y_arr[int(src_idx)],
                label_preservation_policy=self.label_preservation_policy,
                justification=self.justification,
                random_seed=int(self.random_state) + idx_out + 1,
            )
            with Image.open(io.BytesIO(aug_png)) as out_im:
                out_gray = _to_grayscale(np.asarray(out_im.convert("RGB"), dtype=np.float32) / 255.0)
            flat = np.clip(out_gray.ravel(), 0.0, 1.0)
            for j, col in enumerate(grid_cols):
                row_dict[col] = round(float(flat[j]), 6)
            if "gray_mean" in row_dict:
                row_dict["gray_mean"] = round(float(flat.mean()), 6)
            if "gray_std" in row_dict:
                row_dict["gray_std"] = round(float(flat.std()), 6)
            synth_rows.append(row_dict)
            lineage.append(
                {
                    "output_row_id": n_orig + idx_out,
                    "source_row_id": int(src_idx),
                    "is_synthetic": True,
                    "operation": "image_spatial_augment",
                    "seed": int(self.random_state) + idx_out + 1,
                }
            )

        X_out = pd.concat([df.reset_index(drop=True), pd.DataFrame(synth_rows, columns=df.columns)], ignore_index=True)
        y_out = np.concatenate([y_arr, y_arr[chosen]])
        self.lineage_ = lineage
        self.synthetic_constraint_violations_ = 0
        return X_out, y_out
