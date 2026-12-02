import numpy as np
import pandas as pd
import pymorphy3
from scipy import sparse
from typing import Callable
from rank_bm25 import BM25Plus

# Класс Vector был создан для того,
# чтобы можно было работать с разными методами поиска одинаковым способом.
# Это упрощает сравнение моделей, расчёт метрик и дальнейшее построение ансамблей.

class Vector:
    """Класс для векторизации текстов и поиска
    наиболее релевантных фрагментов для каждого вопроса.
    Поддерживает различные методы векторизации и BM25."""
    def __init__(
        self,
        frag_df: pd.DataFrame,
        q_df: pd.DataFrame,
        vectorizer: Callable,  # Функция должна принимать вопросы, тексты. Возвращает матрицу вопросов, матрицу текстов
        max_count_frag: int = 5,
        min_dist: float | None = None,
        text_col: str = "Текст_фрагмента",
        **kvargs
    ) -> None:  # Параметры для передаваемой модели
        self.frag_df = frag_df
        self.q_df = q_df
        self.max_count_frag = max_count_frag
        self.min_dist = min_dist
        self.vectorizer = vectorizer
        self.param = kvargs
        self.text_col = text_col

    def preprocess(self, texts, str_from_strip=None):
        pos_map = {
            "NOUN": "NOUN",
            "ADJF": "ADJ",
            "ADJS": "ADJ",
            "COMP": "ADJ",
            "VERB": "VERB",
            "INFN": "VERB",
            "PRTF": "VERB",
            "PRTS": "VERB",
            "GRND": "VERB",
            "NUMR": "NUM",
            "ADVB": "ADV",
            "NPRO": "PRON",
            "PRED": "ADV",
            "PREP": "ADP",
            "CONJ": "CCONJ",
            "PRCL": "PART",
            "INTJ": "INTJ",
        }

        if str_from_strip is None:
            str_from_strip = "?!,.()':;\"[]{}«»—–"

        morph = pymorphy3.MorphAnalyzer()
        normal_str = []

        for i in texts:
            one_str = []

            for j in i.split():
                j = j.strip(str_from_strip)

                if not j:
                    continue

                par = morph.parse(j)[0]

                if pos_map.get(par.tag.POS) is not None:
                    one_str.append(
                        "_".join([
                            par.normal_form,
                            pos_map[par.tag.POS]
                        ])
                    )

            normal_str.append(" ".join(one_str))

        return normal_str


    def fit(self, str_from_strip=None):
        self.str_from_strip = str_from_strip

        q = self.q_df["Вопрос"]
        text = self.frag_df[self.text_col]

        if "sent_transformer" not in self.vectorizer.__name__:
            res = [
                self.preprocess(q, str_from_strip),
                self.preprocess(text, str_from_strip)
            ]
        else:
            res = [q.tolist(), text.tolist()]

        if "bm25" in self.vectorizer.__name__:

            if self.vectorizer.__name__ == "bm25_plus":
                self.bm25_corpus = [i.split() for i in res[1]]

                self.bm25_model = BM25Plus(
                    self.bm25_corpus,
                    k1=1.5,
                    b=1
                )

                self.bm25_scores = np.array([
                    self.bm25_model.get_scores(i.split())
                    for i in res[0]
                ])

            else:
                res = self.vectorizer(
                    res[0], res[1], **self.param
                )

                if isinstance(res, tuple):
                    self.bm25_scores, self.feature_names = res
                else:
                    self.bm25_scores = res

        else:
            res = self.vectorizer(
                res[0], res[1], **self.param
            )

            self.q, self.text = res[:2]

            if len(res) == 3:
                self.feature_names = res[2]
                
    def transform(self, q_df):
        self.q_df = q_df
        q = q_df["Вопрос"].tolist()

        if self.vectorizer.__name__ == "bm25_plus":

            q = self.preprocess(q, self.str_from_strip)

            self.bm25_scores = np.array([
                self.bm25_model.get_scores(i.split())
                for i in q
            ])

        elif self.vectorizer.__name__ in (
            "sent_transformer_deepvk",
            "sent_transformer_multilingual"
        ):

            if self.vectorizer.__name__ == "sent_transformer_multilingual":
                q = ["query: " + i for i in q]

            self.q = self.param["model"].encode(
                q,
                normalize_embeddings=True
            )

        else:
            raise NotImplementedError(
                "transform не реализован для этой модели"
            )

    def cos_likeness(self) -> np.ndarray:
        """Считает косинусово сходство для каждого вопроса с каждым куском текста
        На выходе матрица из нумпая, в которой числа
        cos_like[0] - косинусовы сходства для первого вопроса с каждой частью текста
        cos_like[0, 1] - косинусово сходство между первым вопросом и второй частью текста
        Возвращает np.ndrray, к сожалению, я не знаю, как оставить разреженную матрицу,
        но в результате не должно быть много нулей"""
        q_vectors = self.q
        text_vectors = self.text
        if sparse.issparse(q_vectors) != sparse.issparse(text_vectors):
            raise ValueError(
                "Типы данных должны быть одинаковые у q_vectors и у text_vectors"
            )
        if sparse.issparse(q_vectors):
            norm_q = (
                ((q_vectors.multiply(q_vectors)).sum(axis=1)).A1
            ) ** 0.5  # multiply - это "*" для разеженных матриц
            norm_text = (((text_vectors.multiply(text_vectors)).sum(axis=1)).A1) ** 0.5
        elif isinstance(q_vectors, np.ndarray):
            norm_q = np.linalg.norm(q_vectors, axis=1)
            norm_text = np.linalg.norm(text_vectors, axis=1)

        scal_products = q_vectors @ text_vectors.T

        if sparse.issparse(scal_products):
            scal_products = scal_products.toarray()
        norm_products = norm_q[:, None] * norm_text[None, :]

        cos_like = np.divide(
            scal_products,
            norm_products,
            out=np.zeros_like(scal_products, dtype=float),
            where=norm_products != 0,
        )
        
        return cos_like

    def bm25_likeness(self) -> np.ndarray:
        """Возвращает: матрицу оценок релевантности BM25,
        полученную при вызове метода fit."""
        return self.bm25_scores

    def predict(self) -> list[np.ndarray]:
        """Сортирует элементы для каждого вопроса и отбирает те,
        у которых расстояние больше порога и не более заданного количества элементов,
        если таких элементов нет, то в модель не будет подаваться ни один фрагмент
        и модель сама будет искать ответ
        Функция вохвращает списко нумпай массивов,
        в которых лежат индексы каждого фрагмента текста."""
        if "bm25" in self.vectorizer.__name__:
            self.cos_like = self.bm25_likeness()
        else:
            self.cos_like = self.cos_likeness()
        cos_like = self.cos_like
        max_count_frag = self.max_count_frag
        min_dist = self.min_dist
        sorted_cos_like_idx = np.argsort(cos_like)[:, ::-1]
        smal_sorted_cos_like_idx = sorted_cos_like_idx[:, :max_count_frag]

        if min_dist is not None:
            sorted_cos_like = np.take_along_axis(
                cos_like, smal_sorted_cos_like_idx, axis=1
            )  # отсортировали именно массив
            bol = sorted_cos_like >= min_dist
            res = []
            for i in range(smal_sorted_cos_like_idx.shape[0]):
                res.append(smal_sorted_cos_like_idx[i][bol[i]])
            return [i + 1 for i in res]

        return [i + 1 for i in list(smal_sorted_cos_like_idx)]