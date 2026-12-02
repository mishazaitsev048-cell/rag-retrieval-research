"""Local retrieval using the research project's Vector and ansombl_mean."""
from pathlib import Path
from threading import RLock
import gc
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from .vector import Vector
from .ensemble import ansombl_mean
from .vectorizers import bm25_plus, sent_transformer_deepvk, sent_transformer_multilingual

ROOT = Path(__file__).resolve().parents[1]
FRAGMENTS = ROOT / 'data' / 'фрагменты_с_кратким_содержанием (1).csv'
QUESTIONS = ROOT / 'data' / 'rag_ground_truth_100.csv'
WEIGHTS = [0.5143, 0.1714, 0.2286, 0.0857]
MODEL_NAMES = ('deepvk/USER-bge-m3', 'intfloat/multilingual-e5-base')
COLUMNS = ['ID_фрагмента', 'Краткое_содержание', 'Текст_фрагмента']


def read_csv(path):
    if not Path(path).is_file():
        raise FileNotFoundError(f'Отсутствует файл: {path}')
    return pd.read_csv(path, encoding='utf-8-sig')


def load_data(frag_path=FRAGMENTS, question_path=QUESTIONS):
    fragments = read_csv(frag_path)
    if not set(COLUMNS).issubset(fragments.columns):
        raise ValueError(f'В CSV фрагментов необходимы столбцы: {COLUMNS}')
    fragments = fragments[COLUMNS].reset_index(drop=True)
    if len(fragments) != 254 or not np.array_equal(fragments[COLUMNS[0]].to_numpy(), np.arange(1, 255)):
        raise ValueError('Ожидаются 254 фрагмента с ID от 1 до 254 строго в исходном порядке (как в ноутбуке).')
    for col in COLUMNS[1:]:
        if not fragments[col].map(lambda x: isinstance(x, str) and bool(x.strip())).all():
            raise ValueError(f'Пустой или некорректный текст в столбце {col}')
    questions = read_csv(question_path)
    if len(questions) != 100 or 'Вопрос' not in questions or not questions['Вопрос'].map(lambda x: isinstance(x, str) and bool(x.strip())).all():
        raise ValueError('Для исследовательской стандартизации нужен исходный rag_ground_truth_100.csv со 100 вопросами в исходном порядке.')
    train, _ = train_test_split(questions[['Вопрос']], test_size=0.2, random_state=1)
    return fragments, train.reset_index(drop=True)


def is_oom(exc):
    return 'out of memory' in str(exc).lower() or 'cuda error: memory allocation' in str(exc).lower()


class SearchEngine:
    def __init__(self, fragments, calibration, deepvk, e5, device='cpu', batch_size=4, progress=lambda _: None):
        self.fragments = fragments.reset_index(drop=True)
        self.device = device
        self.lock = RLock()  # Vector mutates its query state; protect the shared Streamlit cache.
        self.models = [
            Vector(self.fragments, calibration, bm25_plus),
            Vector(self.fragments, calibration, sent_transformer_deepvk, model=deepvk, batch_size=batch_size),
            Vector(self.fragments, calibration, sent_transformer_deepvk, text_col='Краткое_содержание', model=deepvk, batch_size=batch_size),
            Vector(self.fragments, calibration, sent_transformer_multilingual, text_col='Краткое_содержание', model=e5, batch_size=batch_size),
        ]
        self.normalization = []
        for model, label in zip(self.models, ['BM25+ · полный текст', 'USER-bge-m3 · полный текст', 'USER-bge-m3 · краткое содержание', 'E5 · краткое содержание']):
            progress('Индексирование: ' + label)
            model.fit()
            model.predict()
            self._check_scores(model.cos_like, len(calibration))
            mean, std = float(model.cos_like.mean()), float(model.cos_like.std())
            if not np.isfinite(mean) or not np.isfinite(std) or std <= 0:
                raise ValueError(f'Некорректная калибровка: {label}, std={std}')
            self.normalization.append((mean, std))
        self.ensemble = ansombl_mean(self.models, koefs=WEIGHTS.copy())

    def _check_scores(self, scores, n_queries):
        if scores.shape != (n_queries, len(self.fragments)) or not np.isfinite(scores).all():
            raise ValueError('Матрица оценок не соответствует размеру корпуса либо содержит NaN/inf.')

    def _search(self, question):
        q_df = pd.DataFrame({'Вопрос': [question]})
        for i, model in enumerate(self.models):
            if i == 2:  # Both BGE components share identical query encoding (same model and prefix).
                model.q_df = q_df
                model.q = self.models[1].q
            else:
                model.transform(q_df)
            model.predict()
            self._check_scores(model.cos_like, 1)
        positions = self.ensemble.weight_means(normalization=self.normalization)[0] - 1
        results = []
        for rank, pos in enumerate(positions, 1):
            row = self.fragments.iloc[int(pos)]
            results.append({'rank': rank, 'id': int(row['ID_фрагмента']), 'summary': row['Краткое_содержание'],
                            'text': row['Текст_фрагмента'], 'score': float(self.ensemble.cos_like[0, pos])})
        return results

    def search(self, question):
        if not question.strip():
            raise ValueError('Введите непустой вопрос.')
        with self.lock:
            try:
                return self._search(question.strip())
            except RuntimeError as exc:
                if self.device != 'cuda' or not is_oom(exc):
                    raise
            # Same models, same stored embeddings and calibration; move only encoders.
            import torch
            for i in (1, 3):
                self.models[i].param['model'].to('cpu')
            self.device = 'cpu'
            gc.collect()
            torch.cuda.empty_cache()
            return self._search(question.strip())


def initialize(frag_path=FRAGMENTS, question_path=QUESTIONS, force_cpu=False, progress=lambda _: None):
    fragments, calibration = load_data(frag_path, question_path)
    import torch
    from sentence_transformers import SentenceTransformer
    device = 'cuda' if torch.cuda.is_available() and not force_cpu else 'cpu'

    def build(target):
        progress(f'Загрузка USER-bge-m3 ({target.upper()})')
        deepvk = SentenceTransformer(MODEL_NAMES[0], device=target)
        progress(f'Загрузка multilingual-e5-base ({target.upper()})')
        e5 = SentenceTransformer(MODEL_NAMES[1], device=target)
        return SearchEngine(fragments, calibration, deepvk, e5, target, 4 if target == 'cuda' else 2, progress)

    try:
        return build(device)
    except RuntimeError as exc:
        if device != 'cuda' or not is_oom(exc):
            raise
    gc.collect()
    torch.cuda.empty_cache()
    progress('Недостаточно видеопамяти. Повторная инициализация на CPU.')
    return build('cpu')
