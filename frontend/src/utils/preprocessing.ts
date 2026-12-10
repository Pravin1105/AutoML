import type { PreprocessingSummary } from "../types/api";

/**
 * Format only non-default data-centric preprocessing, cleaning, feature engineering,
 * and training-only augmentation choices into a compact readable summary.
 */
export function formatPreprocessingDiff(prep?: PreprocessingSummary | null): string {
  if (!prep) return "default";
  if (prep.scale_numeric === false && prep.scaler === "none") {
    return "raw baseline (unscaled)";
  }
  const tags: string[] = [];
  if (prep.numeric_impute && prep.numeric_impute !== "median") {
    tags.push(`impute=${prep.numeric_impute}`);
  }
  if (prep.add_missing_indicators) tags.push("missing_ind");
  if (prep.drop_constant_nzv) tags.push("drop_nzv");
  if (prep.collinearity_threshold != null) {
    tags.push(`collinear<${prep.collinearity_threshold}`);
  }
  if (prep.outlier_clip && prep.outlier_clip !== "none") {
    tags.push(`clip=${prep.outlier_clip}`);
  }
  if (prep.numeric_transform && prep.numeric_transform !== "none") {
    tags.push(`transform=${prep.numeric_transform}`);
  }
  if (prep.scaler && prep.scaler !== "standard") {
    tags.push(`scaler=${prep.scaler}`);
  } else if (!prep.scale_numeric) {
    tags.push("unscaled");
  }
  if (prep.categorical_encode && prep.categorical_encode !== "onehot") {
    tags.push(`cat=${prep.categorical_encode}`);
  }
  if (prep.rare_category_min_freq && prep.rare_category_min_freq > 0) {
    tags.push(`rare>=${prep.rare_category_min_freq}`);
  }
  if (prep.text_encode && prep.text_encode !== "tfidf") {
    tags.push(`text=${prep.text_encode}`);
  }
  if (prep.feature_interactions && prep.feature_interactions !== "none") {
    tags.push(`feat=${prep.feature_interactions}`);
  }
  if (prep.feature_selection && prep.feature_selection !== "none") {
    tags.push(`sel=${prep.feature_selection}${prep.select_k ? `(${prep.select_k})` : ""}`);
  }
  if (prep.pca_components != null) {
    tags.push(`pca(${prep.pca_components})`);
  }
  if (prep.class_weight && prep.class_weight !== "none") {
    tags.push(`cw=${prep.class_weight}`);
  }
  if (prep.augmentation && prep.augmentation !== "none") {
    tags.push(`aug=${prep.augmentation}`);
  }
  return tags.length > 0 ? tags.join(", ") : "minimal default";
}
