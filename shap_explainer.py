from math import fsum, isclose

import numpy as np
import pandas as pd
from scipy.sparse import issparse


EFFECT_COLUMN = "Effect (pp)"
SHAP_TOLERANCE = 1e-6


def transformed_sources(preprocessor):
    """Map fitted output positions to raw columns using transformer metadata."""
    names = preprocessor.get_feature_names_out().tolist()
    sources = [None] * len(names)
    inputs = {name: columns for name, _, columns in preprocessor.transformers_}

    imputer = preprocessor.named_transformers_["num"]
    numeric_inputs = list(inputs["num"])
    retained = [
        feature for feature, median in zip(numeric_inputs, imputer.statistics_, strict=True)
        if imputer.keep_empty_features or pd.notna(median)
    ]
    indicators = (
        [] if imputer.indicator_ is None
        else [numeric_inputs[index] for index in imputer.indicator_.features_]
    )
    numeric_sources = retained + indicators
    numeric_output = preprocessor.output_indices_["num"]
    if len(numeric_sources) != numeric_output.stop - numeric_output.start:
        raise ValueError("The numeric SHAP columns could not be mapped to model inputs.")
    sources[numeric_output] = numeric_sources

    # This fitted encoder takes one input, so all its output columns have
    # the same source regardless of the number or spelling of categories.
    if list(inputs["cat"]) != ["category_code"]:
        raise ValueError("The fitted industry encoder has unexpected inputs.")
    categorical_output = preprocessor.output_indices_["cat"]
    sources[categorical_output] = ["category_code"] * (
        categorical_output.stop - categorical_output.start
    )
    if None in sources:
        raise ValueError("Some transformed SHAP columns have no source input.")
    return dict(zip(names, sources, strict=True))


def dense_for_tree_shap(matrix):
    if not issparse(matrix):
        return np.asarray(matrix)
    # XGBoost treats implicit sparse entries as missing. A normal toarray()
    # would turn them into literal zeros and could change the tree paths.
    entries = matrix.tocoo()
    dense = np.full(matrix.shape, np.nan, dtype=np.float64)
    dense[entries.row, entries.col] = entries.data
    return dense


class ClosureExplainer:
    def __init__(self, artifact, factor_labels):
        import shap

        pipeline = artifact["pipeline"]
        self.preprocessor = pipeline.named_steps["prep"]
        model = pipeline.named_steps["model"]
        if model.objective != "binary:logistic" or list(model.classes_) != [0, 1]:
            raise ValueError("Tree SHAP expects a binary logistic XGBoost model with classes 0 and 1.")
        if artifact["classes"] != {0: "Closed", 1: "Acquired"} or artifact["closed_column"] != 0:
            raise ValueError("The saved class mapping does not match the Closed SHAP conversion.")

        self.features = list(artifact["features"])
        sources = transformed_sources(self.preprocessor)
        self.factor_order = [factor_labels[source] for source in sources.values()]
        background = artifact["explanation_background"][self.features]
        transformed_background = dense_for_tree_shap(self.preprocessor.transform(background))
        self.explainer = shap.TreeExplainer(
            model,
            data=transformed_background,
            feature_names=list(sources),
            feature_perturbation="interventional",
            model_output="probability",
        )
        self.acquired_baseline = float(np.asarray(self.explainer.expected_value).item())
        reference = pipeline.predict_proba(background)[:, 1].mean(dtype=np.float64)
        if not isclose(self.acquired_baseline, reference, rel_tol=0, abs_tol=SHAP_TOLERANCE):
            raise ValueError("The Tree SHAP baseline does not match the training reference scores.")

    def explain(self, row, closed_score):
        transformed = dense_for_tree_shap(self.preprocessor.transform(row[self.features]))
        result = self.explainer(transformed, check_additivity=False)
        values = np.asarray(result.values)
        if values.shape != (1, len(self.factor_order)) or not np.isfinite(values).all():
            raise ValueError("Tree SHAP did not return one finite effect per transformed column.")

        # Tree SHAP returns class 1 (Acquired). Closed is its complement,
        # so the baseline is complemented and every effect changes sign.
        baseline = 1 - self.acquired_baseline
        by_factor = {factor: [] for factor in self.factor_order}
        for factor, effect in zip(self.factor_order, values[0], strict=True):
            by_factor[factor].append(-float(effect))
        effects = [fsum(parts) for parts in by_factor.values()]
        if not isclose(baseline + fsum(effects), closed_score, rel_tol=0, abs_tol=SHAP_TOLERANCE):
            raise ValueError("The Tree SHAP contributions did not reconcile with the Closure Score.")
        factors = pd.DataFrame(
            {"Factor": list(by_factor), EFFECT_COLUMN: [100 * effect for effect in effects]}
        )
        return baseline, factors.sort_values(EFFECT_COLUMN, key=abs, ascending=False)
