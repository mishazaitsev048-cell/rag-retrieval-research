import numpy as np

# Первые 4 метрики используются для оценки качества моделей
# и их сравнения между собой.

# Метрики где на конце _corr используются для
# создания матрици корреляции предсказания моделй.

def recal_5(true_frag_idx: list, best_frag_idx: list) -> float:
    """Показывает какую долю от всех правильных ответов мы нашли среди 5 предсказанных.
    best_frag_idx - предсказания
    true_frag_idx - верные ответы"""
    if len(true_frag_idx) != len(best_frag_idx):
        raise ValueError("Размеры списков не совпадают")
    res = []
    for i in range(len(true_frag_idx)):
        if len(best_frag_idx[i]) > 5:
            set_true, set_best = set(true_frag_idx[i]), set(best_frag_idx[i][:5])
        else:
            set_true, set_best = set(true_frag_idx[i]), set(best_frag_idx[i])
        if len(set_true) == 0:
            continue
        res.append(len(set_true & set_best) / len(set_true))
    return sum(res) / len(res) if res else 0.0


def mrr_5(true_frag_idx: np.ndarray, best_frag_idx: list) -> float:
    """Показывает насколько высоко из первых 5 предсказанных находится верный ответ.
    best_frag_idx - предсказания
    true_frag_idx - верные ответы"""
    if len(true_frag_idx) != len(best_frag_idx):
        raise ValueError("Размеры списков не совпадают")
    res = []
    for i in range(len(best_frag_idx)):
        mi_i = 6
        if len(best_frag_idx[i]) > 5:
            best_frags = best_frag_idx[i][:5]
        else:
            best_frags = best_frag_idx[i].copy()
        best_frags = list(best_frags)
        if not true_frag_idx[i]:
            continue
        for j in true_frag_idx[i]:
            try:
                idx = best_frags.index(j)
            except ValueError:
                idx = 6
            else:
                idx += 1
            if mi_i > idx:
                mi_i = idx
        if mi_i == 6:
            res.append(0.0)
        else:
            res.append(1 / mi_i)
    return sum(res) / len(res) if res else 0.0


def precision_5(true_frag_idx: list, best_frag_idx: list) -> float:
    """Показывает какая доля от 5 предсказанных ответов является верной.
    best_frag_idx - предсказания
    true_frag_idx - верные ответы"""
    if len(true_frag_idx) != len(best_frag_idx):
        raise ValueError("Размеры списков не совпадают")
    res = []
    for i in range(len(true_frag_idx)):
        if len(best_frag_idx[i]) > 5:
            set_true, set_best = set(true_frag_idx[i]), set(best_frag_idx[i][:5])
        else:
            set_true, set_best = set(true_frag_idx[i]), set(best_frag_idx[i])
        if len(set_true) == 0:
            continue
        if len(set_best) == 0:
            res.append(0.0)
        else:
            res.append(len(set_true & set_best) / 5)
    return sum(res) / len(res) if res else 0.0


def success_5(true_frag_idx: list, best_frag_idx: list) -> float:
    """Если в первых 5 предсказанных фрагментах есть хотя бы 1 верный, то 1, иначе 0.
    На выходе доля вопросов, для которых мы угадали хотя бы 1 фрагмент
    best_frag_idx - предсказания
    true_frag_idx - верные ответы"""
    if len(true_frag_idx) != len(best_frag_idx):
        raise ValueError("Размеры списков не совпадают")
    res = []
    for i in range(len(true_frag_idx)):
        if len(best_frag_idx[i]) > 5:
            set_true, set_best = set(true_frag_idx[i]), set(best_frag_idx[i][:5])
        else:
            set_true, set_best = set(true_frag_idx[i]), set(best_frag_idx[i])
        if len(set_true) == 0:
            continue
        if len(set_true - set_best) < len(set_true):
            res.append(1)
        else:
            res.append(0)
    try:
        return sum(res) / len(res)
    except ZeroDivisionError:
        return np.nan


def success_5_corr(true_frag_idx: list, best_frag_idx: list) -> list:
    """Если в первых 5 предсказанных фрагментах есть хотя бы 1 верный, то 1, иначе 0.
    На выходе предсказания для каждого вопроса т.е. список из 0 и 1
    best_frag_idx - предсказанияН
    true_frag_idx - верные ответы"""
    if len(true_frag_idx) != len(best_frag_idx):
        raise ValueError("Размеры списков не совпадают")
    res = []
    for i in range(len(true_frag_idx)):
        if len(best_frag_idx[i]) > 5:
            set_true, set_best = set(true_frag_idx[i]), set(best_frag_idx[i][:5])
        else:
            set_true, set_best = set(true_frag_idx[i]), set(best_frag_idx[i])
        if len(set_true) == 0:
            continue
        if len(set_true - set_best) < len(set_true):
            res.append(1)
        else:
            res.append(0)
    return res


def recal_5_corr(true_frag_idx: list, best_frag_idx: list) -> list:
    """Показывает какую долю от всех правильных ответов мы нашли среди 5 предсказанных.
    На выходе список из этих долей для каждого вопроса
    best_frag_idx - предсказания
    true_frag_idx - верные ответы"""
    if len(true_frag_idx) != len(best_frag_idx):
        raise ValueError("Размеры списков не совпадают")
    res = []
    for i in range(len(true_frag_idx)):
        if len(best_frag_idx[i]) > 5:
            set_true, set_best = set(true_frag_idx[i]), set(best_frag_idx[i][:5])
        else:
            set_true, set_best = set(true_frag_idx[i]), set(best_frag_idx[i])
        if len(set_true) == 0:
            continue
        res.append(len(set_true & set_best) / len(set_true))
    return res