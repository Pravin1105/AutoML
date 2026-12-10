import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from app.core.config import Settings
from app.ml.augmentation import apply_training_augmentation
from app.ml.image_dataset import (
    ImageFeatureConfig,
    encode_preprocessed_preview_data_url,
    extract_image_and_features,
    extract_zip_image_dataset,
)
from app.ml.profiler import DatasetValidationError, is_free_text_series, load_and_validate_csv


@dataclass
class ModalityIngestResult:
    """Canonical dataframe plus modality identity and persisted configuration."""

    df: pd.DataFrame
    modality: str
    modality_config: Dict[str, Any]
    cleanup_source: bool = False


class BaseModalityAdapter(ABC):
    """Common interface for dataset-agnostic modality ingestion and inference extraction."""

    modality_id: str = "base"
    supported_extensions: Tuple[str, ...] = ()

    def can_handle(self, filename: str) -> bool:
        lower = (filename or "").lower().strip()
        return any(lower.endswith(ext) for ext in self.supported_extensions)

    @abstractmethod
    def ingest(
        self,
        source_path: Path,
        output_csv_path: Path,
        app_settings: Settings,
    ) -> ModalityIngestResult:
        """Validate, extract canonical tabular representation, and return persisted modality metadata."""

    def supported_training_augmentations(self) -> List[str]:
        return ["none", "minority_oversample", "minority_jitter", "gaussian_jitter"]

    def augment_training_partition(
        self,
        X_train: pd.DataFrame,
        y_train: Any,
        *,
        task_type: Any,
        preprocessing: Any,
        random_seed: int = 42,
    ) -> Tuple[pd.DataFrame, Any]:
        """Apply modality-aware augmentation strictly to a training partition."""
        return apply_training_augmentation(
            X_train,
            y_train,
            task_type=task_type,
            preprocessing=preprocessing,
            random_seed=random_seed,
        )

    @abstractmethod
    def extract_inference_record(
        self,
        raw_input: Any,
        modality_config: Dict[str, Any],
        expected_columns: Optional[List[str]] = None,
    ) -> Tuple[Dict[str, Any], Optional[str]]:
        """Transform a single serving input using identical training preprocessing and return optional preview URL."""


class TabularModalityAdapter(BaseModalityAdapter):
    """Adapter for structured CSV datasets (numeric, categorical, boolean, and auto-detected text)."""

    modality_id = "tabular"
    supported_extensions = (".csv",)

    def ingest(
        self,
        source_path: Path,
        output_csv_path: Path,
        app_settings: Settings,
    ) -> ModalityIngestResult:
        df = load_and_validate_csv(
            str(output_csv_path if output_csv_path.exists() else source_path),
            max_rows=app_settings.max_rows,
            max_columns=app_settings.max_columns,
        )
        text_columns = [
            col
            for col in df.columns
            if not pd.api.types.is_numeric_dtype(df[col])
            and not pd.api.types.is_bool_dtype(df[col])
            and is_free_text_series(df[col], col_name=col)
        ]
        resolved_modality = "tabular_mixed_text" if text_columns else "tabular"
        return ModalityIngestResult(
            df=df,
            modality=resolved_modality,
            modality_config={"text_columns": text_columns},
            cleanup_source=False,
        )

    def extract_inference_record(
        self,
        raw_input: Any,
        modality_config: Dict[str, Any],
        expected_columns: Optional[List[str]] = None,
    ) -> Tuple[Dict[str, Any], Optional[str]]:
        if not isinstance(raw_input, dict):
            raise DatasetValidationError("Tabular prediction input must be a feature dictionary.")
        return dict(raw_input), None


class ImageArchiveModalityAdapter(BaseModalityAdapter):
    """Adapter for class-labeled ZIP image archives with unified training/inference extraction."""

    modality_id = "image_archive"
    supported_extensions = (".zip",)

    def ingest(
        self,
        source_path: Path,
        output_csv_path: Path,
        app_settings: Settings,
    ) -> ModalityIngestResult:
        img_cfg = ImageFeatureConfig.from_app_settings(app_settings)
        df = extract_zip_image_dataset(
            zip_path=source_path,
            output_csv_path=output_csv_path,
            max_rows=app_settings.max_rows,
            config=img_cfg,
        )
        cfg_payload: Dict[str, Any] = img_cfg.model_dump()
        meta_sidecar = output_csv_path.parent / "image_meta.json"
        if meta_sidecar.exists():
            try:
                sidecar_data = json.loads(meta_sidecar.read_text(encoding="utf-8"))
                image_eda = sidecar_data.get("image_eda")
                if isinstance(image_eda, dict):
                    cfg_payload["image_eda"] = image_eda
                    predef = image_eda.get("predefined_split") or {}
                    cfg_payload["has_predefined_split"] = bool(predef.get("has_predefined_split", False))
            except Exception:
                pass
        return ModalityIngestResult(
            df=df,
            modality=self.modality_id,
            modality_config=cfg_payload,
            cleanup_source=True,
        )

    def supported_training_augmentations(self) -> List[str]:
        return ["none", "image_spatial", "minority_oversample", "minority_jitter", "gaussian_jitter"]

    def extract_inference_record(
        self,
        raw_input: Any,
        modality_config: Dict[str, Any],
        expected_columns: Optional[List[str]] = None,
    ) -> Tuple[Dict[str, Any], Optional[str]]:
        if not isinstance(raw_input, (bytes, bytearray)):
            raise DatasetValidationError("Image archive prediction expects raw image bytes.")

        if modality_config:
            img_cfg = ImageFeatureConfig.model_validate(modality_config)
        else:
            col_set = set(expected_columns or [])
            grid_cols = sum(1 for c in col_set if c.startswith("grid_"))
            grid_size = int(round(grid_cols ** 0.5)) if grid_cols > 0 else 16
            img_cfg = ImageFeatureConfig(
                grid_size=max(8, min(64, grid_size)),
                include_pixels=grid_cols > 0,
                extract_hog=any(c.startswith("hog_") for c in col_set),
                include_color_stats=("r_mean" in col_set),
                extract_lbp=any(c.startswith("lbp_") for c in col_set),
                extract_color_hist=any(c.startswith("chist_") for c in col_set),
                extract_edge_descriptors=("edge_density" in col_set),
                extract_texture_stats=("tex_contrast" in col_set),
            )

        try:
            features, grid_gray = extract_image_and_features(bytes(raw_input), config=img_cfg)
        except ValueError as exc:
            raise DatasetValidationError(str(exc)) from exc
        preview_url = encode_preprocessed_preview_data_url(grid_gray)
        return features, preview_url


class ModalityRegistry:
    """Extensible registry mapping dataset filenames and modality IDs to adapters."""

    def __init__(self) -> None:
        self._adapters: Dict[str, BaseModalityAdapter] = {}

    def register(self, adapter: BaseModalityAdapter) -> None:
        self._adapters[adapter.modality_id] = adapter

    def get(self, modality_id: str) -> BaseModalityAdapter:
        if modality_id == "tabular_mixed_text" and "tabular" in self._adapters:
            return self._adapters["tabular"]
        adapter = self._adapters.get(modality_id)
        if adapter is None:
            raise DatasetValidationError(f"Unsupported dataset modality: '{modality_id}'.")
        return adapter

    def resolve_for_filename(self, filename: str) -> BaseModalityAdapter:
        for adapter in self._adapters.values():
            if adapter.can_handle(filename):
                return adapter
        exts = ", ".join(self.list_supported_extensions())
        raise DatasetValidationError(f"Unsupported file format. Supported extensions: {exts}.")

    def list_supported_extensions(self) -> List[str]:
        seen: List[str] = []
        for adapter in self._adapters.values():
            for ext in adapter.supported_extensions:
                if ext not in seen:
                    seen.append(ext)
        return seen

    def list_modalities(self) -> List[str]:
        return list(self._adapters.keys())


default_modality_registry = ModalityRegistry()
default_modality_registry.register(TabularModalityAdapter())
default_modality_registry.register(ImageArchiveModalityAdapter())
