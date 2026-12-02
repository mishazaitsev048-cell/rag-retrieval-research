import numpy as np
import pandas as pd

from .vector import Vector
from .metrics import success_5, recal_5


class ansombl_mean:
    """Ансамбль моделей поиска на основе усреднения
    стандартизированных оценок релевантности."""
    def __init__(
        self,
        models: list[Vector],
        max_count_frag: int = 5,
        koefs: list[float] | None = None,
    ): 
        self.models = models
        self.koefs = koefs
        self.max_count_frag = max_count_frag

    def weight_means(self, normalization=None) -> list:
        """Вызывает косинусовы расстояния у моделей,
        глобально страндартищирует и усредняет
        по взвешенному среднему.
        Если koefs = None, то усреднение происзодит по арифметическому среднему."""
        if self.koefs is not None and len(self.koefs) != len(self.models):
            raise ValueError(
                "Нужно чтобы количество и порядок весов и моделей совпадали"
            )
        pred_cos_like = []
        if normalization is not None and len(normalization) != len(self.models):
            raise ValueError("Число пар параметров стандартизации не совпадает с числом моделей")
        for i, model in enumerate(self.models):
            cos_like = model.cos_like
            mean_like, std_like = (
                (np.mean(cos_like), np.std(cos_like))
                if normalization is None else normalization[i]
            )
            if std_like == 0:
                st_cos_like = (cos_like - mean_like) + 0.5
            else:
                st_cos_like = (cos_like - mean_like) / std_like
            pred_cos_like.append(st_cos_like)
        pred_cos_like = np.array(pred_cos_like)
        cos_like_mean = np.average(pred_cos_like, axis=0, weights=self.koefs)
        self.cos_like = cos_like_mean
        sorted_cos_like_idx = np.argsort(cos_like_mean, axis=1)[:, ::-1]
        smal_sorted_cos_like_idx = sorted_cos_like_idx[:, : self.max_count_frag]
        return list(smal_sorted_cos_like_idx + 1)


def search_ansanbl_success(
    success_results, corr_success, models, true_frag_idx, alpha=1
    ):
    """Отбирает моделей для ансамбля
    с учётом Success@5 и корреляции предсказаний.
    Возвращает: достигнутое значение Success@5
    и список названий выбранных моделей."""
    ansambl_models = []
    ansambl_models.append(max(success_results.items(), key=lambda x: x[1])[0])
    best_sucess = success_results[ansambl_models[0]]
    while len(ansambl_models) < len(models):
        mean_corr = corr_success.loc[:, ansambl_models].mean(axis=1)
        mean_corr = mean_corr.drop(ansambl_models)
        scores = pd.Series(success_results) * (1 - alpha * mean_corr)
        scores = scores.drop(ansambl_models)
        new_model = scores.idxmax()
        ansambl_models.append(new_model)
        ansamb = ansombl_mean([models[i] for i in ansambl_models])
        sucess_new = success_5(true_frag_idx, ansamb.weight_means())
        if sucess_new <= best_sucess:
            ansambl_models.pop()
            break
        best_sucess = sucess_new
    return best_sucess, ansambl_models


def search_ansanbl_recall(
    recall_results, corr_recal, models, true_frag_idx, alpha=1
    ):
    """Отбирает моделей для ансамбля
    с учётом Recall@5 и корреляции предсказаний.
    Возвращает: достигнутое значение Recall@5
    и список названий выбранных моделей."""
    ansambl_models = []
    ansambl_models.append(max(recall_results.items(), key=lambda x: x[1])[0])
    best_sucess = recall_results[ansambl_models[0]]
    while len(ansambl_models) < len(models):
        mean_corr = corr_recal.loc[:, ansambl_models].mean(axis=1)
        mean_corr = mean_corr.drop(ansambl_models)
        scores = pd.Series(recall_results) * (1 - alpha * mean_corr)
        scores = scores.drop(ansambl_models)
        new_model = scores.idxmax()
        ansambl_models.append(new_model)
        ansamb = ansombl_mean([models[i] for i in ansambl_models])
        sucess_new = recal_5(true_frag_idx, ansamb.weight_means())
        if sucess_new <= best_sucess:
            ansambl_models.pop()
            break
        best_sucess = sucess_new
    return best_sucess, ansambl_models