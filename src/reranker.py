import numpy as np
import pandas as pd

from sentence_transformers import CrossEncoder


def reranker(
        best_frag_ansamb_long_frag_short_frag_per: list | np.ndarray,
        rerank: CrossEncoder,
        q_df: pd.DataFrame,
        frag_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Переранжирует найденные фрагменты по оценкам
    релевантности реранкера.
    Возвращает: матрицу оценок релевантности и идентификаторы
    5 наиболее релевантных фрагментов для каждого вопроса.
    best_frag_ansamb_long_frag_short_frag_per - предсказания ансамбля
    rerank - модель реранжирования
    q_df - датафрейм с вопросами
    frag_df - датафрейм с фрагментами"""
    pairs = []
    for i, frags in enumerate(best_frag_ansamb_long_frag_short_frag_per):
        que = q_df["Вопрос"].iloc[i]

        for frag_id in frags:
            text = frag_df["Текст_фрагмента"].iloc[frag_id - 1]
            pairs.append((que, text))

    scores = rerank.predict(pairs, batch_size=8, show_progress_bar=True)
    scores = scores.reshape(len(q_df), 20)
    sorted_idx = np.argsort(scores, axis=1)[:, ::-1]
    best_idx = sorted_idx[:, :5]
    best_frag_reranker = np.take_along_axis(
        np.array(best_frag_ansamb_long_frag_short_frag_per), best_idx, axis=1
    )
    return best_frag_reranker, scores