"""Optional real-model check against the 20-question holdout in the research notebook."""
import argparse
import ast
import numpy as np
from sklearn.model_selection import train_test_split
from src.search_engine import initialize, read_csv, QUESTIONS
from src.metrics import recal_5, mrr_5, precision_5, success_5


def main():
    parser = argparse.ArgumentParser(description='Проверка итогового ансамбля на отложенной выборке исследования')
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()
    questions = read_csv(QUESTIONS)
    if 'ID_правильных_фрагментов' not in questions:
        raise ValueError('В CSV отсутствует ID_правильных_фрагментов')
    _, val = train_test_split(questions, test_size=0.2, random_state=1)
    truth = val['ID_правильных_фрагментов'].apply(ast.literal_eval).tolist()
    engine = initialize(force_cpu=args.cpu, progress=print)
    found = [[item['id'] for item in engine.search(q)] for q in val['Вопрос']]
    print('\nМетрика       Приложение  Ноутбук (сохранённый вывод)')
    for name, func, ref in [('Recall@5', recal_5, .9125), ('MRR@5', mrr_5, .8975), ('Precision@5', precision_5, .28), ('Success@5', success_5, 1.)]:
        value = func(truth, found)
        print(f'{name:12}  {value:10.4f}  {ref:10.4f}')
    print('Параметры стандартизации (mean, std):')
    print(np.array(engine.normalization))
    print('Отличия возможны из-за версий моделей, библиотек и численной точности CPU/GPU.')

if __name__ == '__main__':
    main()
