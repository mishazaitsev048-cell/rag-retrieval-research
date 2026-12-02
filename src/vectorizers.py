from __future__ import annotations

import numpy as np
import random

from pathlib import Path
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from rank_bm25 import BM25Okapi, BM25Plus


DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def tfidf(q: list[str], text: list[str]) -> tuple[sparse.csr_matrix, sparse.csr_matrix, np.ndarray]:
    """Векторизует вопросы и фрагменты методом TF-IDF.
    Возвращает: разреженные матрицы вопросов и фрагментов,
    а также названия признаков.
    q - список вопросов
    text - список фрагментов"""
    model = TfidfVectorizer()
    text_mx = model.fit_transform(text)
    q_mx = model.transform(q)
    return q_mx, text_mx, model.get_feature_names_out()


def word2vec(
    q: list[str],
    text: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Векторизует вопросы и фрагменты путём усреднения
    векторов слов предобученной модели Word2Vec.
    Возвращает: матрицы векторов вопросов и фрагментов,
    а также матрицу векторов слов модели.
    q - список вопросов
    text - список фрагментов"""
    import gensim.downloader as api
    res_text = []
    model = api.load("word2vec-ruscorpora-300")
    for i in text:
        i = i.split()
        i = list(filter(lambda x: x in model, i))
        if len(i) == 0:
            vec = np.zeros(model.vector_size)
        else:
            vec = model[i].mean(axis=0)
        res_text.append(vec)
    res_q = []
    for i in q:
        i = i.split()
        i = list(filter(lambda x: x in model, i))
        if len(i) == 0:
            vec = np.zeros(model.vector_size)
        else:
            vec = model[i].mean(axis=0)
        res_q.append(vec)
    return np.array(res_q), np.array(res_text), model.vectors


def word2vec_mean_tf_idf(q: list[str], text: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Векторизует вопросы и фрагменты путём взвешенного
    усреднения векторов слов предобученной модели Word2Vec.
    В качестве весов используются значения TF-IDF.
    Возвращает: матрицы векторов вопросов и фрагментов,
    а также матрицу векторов слов модели.
    q - список вопросов
    text - список фрагментов"""
    import gensim.downloader as api
    res_text = []
    tfidf = TfidfVectorizer(lowercase=False, token_pattern=r"(?u)\b[\w-]+\b")
    tfidf.fit(text)
    model = api.load("word2vec-ruscorpora-300")
    for i in text:
        i = i.split()
        i = list(filter(lambda x: x in model, i))
        if len(i) == 0:
            vec = np.zeros(model.vector_size)
        else:
            weights_tfidf = tfidf.transform([" ".join(i)]).toarray()[0]
            words = list(set(i))
            weights = []
            for word in words:
                idx = tfidf.vocabulary_[word]
                weights.append(weights_tfidf[idx])
            vec = np.average(model[words], axis=0, weights=weights)
        res_text.append(vec)
    res_q = []
    for i in q:
        i = i.split()
        i = list(filter(lambda x: x in model, i))
        if len(i) == 0:
            vec = np.zeros(model.vector_size)
        else:
            weights_tfidf = tfidf.transform([" ".join(i)]).toarray()[0]
            words = list(set(i))
            weights = []
            for word in words:
                if word in tfidf.vocabulary_:
                    idx = tfidf.vocabulary_[word]
                    weights.append(weights_tfidf[idx])
                else:
                    weights.append(0.0)
            if sum(weights) == 0:
                vec = model[i].mean(axis=0)
            else:
                vec = np.average(model[words], axis=0, weights=weights)
        res_q.append(vec)
    return np.array(res_q), np.array(res_text), model.vectors


def word2vec_stady(q: list[str], text: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Дообучает Word2Vec на текстовых фрагментах
    с использованием предобученных векторов слов.
    Векторизация выполняется путём усреднения векторов слов.
    Возвращает: матрицы векторов вопросов и фрагментов.
    q - список вопросов
    text - список фрагментов"""
    from gensim.models import Word2Vec
    res_text = []
    res_q = []
    sentences = [i.split() for i in text]
    model = Word2Vec(vector_size=300, min_count=1, workers=11, window=10, alpha=0.005)
    model.build_vocab(sentences)
    model.wv.vectors_lockf = np.ones(len(model.wv), dtype=np.float32)
    model.wv.intersect_word2vec_format(
        str(DATA_DIR / "pretrained_vectors.txt"),
        binary=False,
        lockf=1.0,
    )
    model.train(sentences, total_examples=model.corpus_count, epochs=10)
    for i in text:
        i = i.split()
        i = list(filter(lambda x: x in model.wv, i))
        if len(i) == 0:
            vec = np.zeros(model.vector_size)
        else:
            vec = model.wv[i].mean(axis=0)
        res_text.append(vec)

    for i in q:
        i = i.split()
        i = list(filter(lambda x: x in model.wv, i))
        if len(i) == 0:
            vec = np.zeros(model.vector_size)
        else:
            vec = model.wv[i].mean(axis=0)
        res_q.append(vec)
    return np.array(res_q), np.array(res_text)


def word2vec_tfidf_stady(q: list[str], text: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Дообучает Word2Vec на текстовых фрагментах
    с использованием предобученных векторов слов.
    Векторизация выполняется путём взвешенного усреднения
    векторов слов с использованием весов TF-IDF.
    Возвращает: матрицы векторов вопросов и фрагментов.
    q - список вопросов
    text - список фрагментов"""
    from gensim.models import Word2Vec
    res_text = []
    res_q = []
    sentences = [i.split() for i in text]
    model = Word2Vec(vector_size=300, min_count=1, workers=4, window=5, alpha=0.005)
    model.build_vocab(sentences)
    model.wv.vectors_lockf = np.ones(len(model.wv), dtype=np.float32)
    model.wv.intersect_word2vec_format(
        str(DATA_DIR / "pretrained_vectors.txt"),
        binary=False,
        lockf=1.0,
    )
    model.train(sentences, total_examples=model.corpus_count, epochs=10)

    tfidf = TfidfVectorizer(lowercase=False, tokenizer=str.split, token_pattern=None)
    tfidf.fit(text)
    for i in text:
        i = i.split()
        i = list(filter(lambda x: x in model.wv, i))
        if len(i) == 0:
            vec = np.zeros(model.vector_size)
        else:
            weights_tfidf = tfidf.transform([" ".join(i)]).toarray()[0]
            words = list(set(i))
            weights = []
            for word in words:
                idx = tfidf.vocabulary_[word]
                weights.append(weights_tfidf[idx])
            vec = np.average(model.wv[words], axis=0, weights=weights)
        res_text.append(vec)

    for i in q:
        i = i.split()
        i = list(filter(lambda x: x in model.wv, i))
        if len(i) == 0:
            vec = np.zeros(model.vector_size)
        else:
            weights_tfidf = tfidf.transform([" ".join(i)]).toarray()[0]
            words = list(set(i))
            weights = []
            for word in words:
                if word in tfidf.vocabulary_:
                    idx = tfidf.vocabulary_[word]
                    weights.append(weights_tfidf[idx])
                else:
                    weights.append(0.0)
            if sum(weights) == 0:
                vec = model.wv[i].mean(axis=0)
            else:
                vec = np.average(model.wv[words], axis=0, weights=weights)
        res_q.append(vec)
    return np.array(res_q), np.array(res_text)


def bm25(q: list[str], text: list[str]) -> tuple[np.ndarray, list[str]]:
    """Рассчитывает оценки релевантности фрагментов
    для каждого вопроса методом BM25Okapi.
    Возвращает: матрицу оценок релевантности
    и список слов словаря модели.
    q - список вопросов
    text - список фрагментов"""
    sentences = [i.split() for i in text]
    model = BM25Okapi(corpus=sentences, k1=1.5, b=1)
    res = []
    for i in q:
        i = i.split()
        vec = model.get_scores(i)
        res.append(vec)

    return np.array(res), list(model.idf.keys())


def bm25_plus(q: list[str], text: list[str]) -> np.ndarray:
    """Рассчитывает оценки релевантности фрагментов
    для каждого вопроса методом BM25Plus.
    Возвращает: матрицу оценок релевантности.
    q - список вопросов
    text - список фрагментов"""
    sentences = [i.split() for i in text]
    model = BM25Plus(corpus=sentences, k1=1.5, b=1)
    res = []
    for i in q:
        i = i.split()
        vec = model.get_scores(i)
        res.append(vec)

    return np.array(res)

def transformer_encode(
    q: list[str],
    text: list[str],
    model: SentenceTransformer,
    max_tokens: int,
    query_prefix: str = "",
    passage_prefix: str = "",
    batch_size: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Векторизует вопросы и фрагменты с помощью трансформера.
    Длинные фрагменты разбивает на части и усредняет их эмбеддинги.
    Вспомогательная функция для различных трансформеров."""
    res_text = []
    cou = []
    res = []

    for i in text:
        tokens = model.tokenizer.tokenize(i)
        c = 0

        if len(tokens) > max_tokens:
            for j in range(0, len(tokens), max_tokens):
                c += 1
                part = tokens[j : j + max_tokens]
                part_text = model.tokenizer.convert_tokens_to_string(part)
                res.append(part_text)
        else:
            c += 1
            res.append(i)

        cou.append(c)

    res = [passage_prefix + i for i in res]

    enc = model.encode(
        res,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    start = 0
    for c in cou:
        res_text.append(enc[start : start + c].mean(axis=0))
        start += c

    q = [query_prefix + i for i in q]

    res_q = model.encode(
        q,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    return np.array(res_q), np.array(res_text)


def sent_transformer(q: list[str], text: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Векторизует вопросы и фрагменты моделью
    paraphrase-multilingual-MiniLM-L12-v2.
    Длинные фрагменты разбиваются на части по 126 токенов
    с последующим усреднением их эмбеддингов.
    Возвращает: матрицы векторов вопросов и фрагментов.
    q - список вопросов
    text - список фрагментов"""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", device="cuda"
    )
    return transformer_encode(q, text, model, max_tokens=126)


def sent_transformer_deepvk(q: list[str], text: list[str], model=None, batch_size: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Векторизует вопросы и фрагменты моделью USER-bge-m3.
    Длинные фрагменты разбиваются на части по 8000 токенов
    с последующим усреднением их эмбеддингов.
    Возвращает: матрицы векторов вопросов и фрагментов.
    q - список вопросов
    text - список фрагментов"""
    if model is None:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("deepvk/USER-bge-m3", device="cuda")
    return transformer_encode(q, text, model, max_tokens=8000, batch_size=batch_size)


def sent_transformer_study(q: list[str], text: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Дообучает модель paraphrase-multilingual-MiniLM-L12-v2
    методом TSDAE на тексте учебника, разбитом на части
    по 126 токенов.
    Векторизует вопросы и фрагменты дообученной моделью.
    Возвращает: матрицы векторов вопросов и фрагментов.
    q - список вопросов
    text - список фрагментов"""
    import fitz
    from datasets import Dataset
    from sentence_transformers import SentenceTransformer
    from sentence_transformers import SentenceTransformerTrainer
    from sentence_transformers import SentenceTransformerTrainingArguments
    from sentence_transformers import losses
    model = SentenceTransformer(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", device="cuda"
    )
    # Дообучение
    doc = fitz.open(DATA_DIR / "voron-ml-1.pdf")
    text_doc = ""
    for i in range(len(doc)):
        page = doc[i].get_text()
        page = page.replace("-\n", "")
        page = page.replace("\n", " ")
        text_doc += page + " "
    tokens = model.tokenizer.encode(
        text_doc, add_special_tokens=False, truncation=False
    )
    train_res = []
    for i in range(0, len(tokens), 126):
        part_toc = tokens[i : i + 126]
        part_text = model.tokenizer.decode(part_toc, skip_special_tokens=True)
        train_res.append(part_text)
    train_df = Dataset.from_dict({"text": train_res})

    def noise_transform(batch, del_ratio=0.6):
        noisy = []
        for i in batch["text"]:
            words = i.split()
            kept = [
                j for j in words if random.random() > del_ratio
            ]  # Созаняем те слова, на итерации которых рандом выкинул числов больше порога

            if not kept and words:
                kept = [random.choice(words)]
            noisy.append(" ".join(kept))
        res = {"noisy": noisy, "text": batch["text"]}
        return res

    train_df.set_transform(
        transform=noise_transform, columns=["text"], output_all_columns=True
    )
    loss = losses.DenoisingAutoEncoderLoss(
        model=model,
        decoder_name_or_path="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        tie_encoder_decoder=True,
    )

    args = SentenceTransformerTrainingArguments(
        output_dir="./tsdae_output",
        num_train_epochs=3,
        per_device_train_batch_size=4,
        learning_rate=10**-6,
        save_strategy="no",
        report_to="none",
    )

    trainer = SentenceTransformerTrainer(
        model=model, args=args, train_dataset=train_df, loss=loss
    )
    print(train_df[0])
    trainer.train()
    print(trainer.state.log_history)
    model.save_pretrained("./tsdae_model")
    return transformer_encode(q, text, model, max_tokens=126)


def sent_transformer_study_predlos(q: list[str], text: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Дообучает модель paraphrase-multilingual-MiniLM-L12-v2
    методом TSDAE на тексте учебника, разделенным на группы
    по 3 предложения.
    Векторизует вопросы и фрагменты дообученной моделью.
    Возвращает: матрицы векторов вопросов и фрагментов.
    q - список вопросов
    text - список фрагментов"""
    import fitz
    from datasets import Dataset
    from razdel import sentenize
    from sentence_transformers import SentenceTransformer
    from sentence_transformers import SentenceTransformerTrainer
    from sentence_transformers import SentenceTransformerTrainingArguments
    from sentence_transformers import losses
    model = SentenceTransformer(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", device="cuda"
    )
    # Дообучение
    doc = fitz.open(DATA_DIR / "voron-ml-1.pdf")
    text_doc = ""
    for i in range(len(doc)):
        page = doc[i].get_text()
        page = page.replace("-\n", "")
        page = page.replace("\n", " ")
        text_doc += page + " "
    sentences = [i.text for i in sentenize(text_doc)]
    train_res = []
    for i in range(
        0, len(sentences), 3
    ):  # Дедим текст по предложениям, с формулами и сокрещениями могут быть проблемы, хз как победить
        group = sentences[i : i + 3]
        train_res.append(" ".join(group))
    print(sum(len(model.tokenizer.tokenize(chunk)) > 126 for chunk in train_res))
    train_df = Dataset.from_dict({"text": train_res})
    print(train_res[1000:1010])

    def noise_transform(batch, del_ratio=0.6):
        noisy = []
        for i in batch["text"]:
            words = i.split()
            kept = [
                j for j in words if random.random() > del_ratio
            ]  # Созаняем те слова, на итерации которых рандом выкинул числов больше порога

            if not kept and words:
                kept = [random.choice(words)]
            noisy.append(" ".join(kept))
        res = {"noisy": noisy, "text": batch["text"]}
        return res

    train_df.set_transform(
        transform=noise_transform, columns=["text"], output_all_columns=True
    )
    loss = losses.DenoisingAutoEncoderLoss(
        model=model,
        decoder_name_or_path="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        tie_encoder_decoder=True,
    )

    args = SentenceTransformerTrainingArguments(
        output_dir="./tsdae_output",
        num_train_epochs=3,
        per_device_train_batch_size=4,
        learning_rate=10**-6,
        save_strategy="no",
        report_to="none",
    )

    trainer = SentenceTransformerTrainer(
        model=model, args=args, train_dataset=train_df, loss=loss
    )
    print(train_df[0])
    trainer.train()
    print(trainer.state.log_history)
    model.save_pretrained("./tsdae_model")
    return transformer_encode(q, text, model, max_tokens=126)


def sent_transformer_multilingual(q: list[str], text: list[str], model=None, batch_size: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Векторизует вопросы и фрагменты моделью multilingual-e5-base
    с использованием префиксов query и passage.
    Длинные фрагменты разбиваются на части по 500 токенов
    с последующим усреднением их эмбеддингов.
    Возвращает: матрицы векторов вопросов и фрагментов.
    q - список вопросов
    text - список фрагментов"""
    if model is None:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("intfloat/multilingual-e5-base", device="cuda")
    return transformer_encode(q, text, model, max_tokens=500, query_prefix="query: ", passage_prefix="passage: ", batch_size=batch_size)


def sent_transformer_study_predlos_multilingual(q: list[str], text: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Дообучает модель multilingual-e5-base методом TSDAE
    на тексте учебника, разбитом на группы по 8 предложений.
    Векторизует вопросы и фрагменты дообученной моделью
    с использованием префиксов query и passage.
    Возвращает: матрицы векторов вопросов и фрагментов.
    q - список вопросов
    text - список фрагментов"""
    import fitz
    from datasets import Dataset
    from razdel import sentenize
    from sentence_transformers import SentenceTransformer
    from sentence_transformers import SentenceTransformerTrainer
    from sentence_transformers import SentenceTransformerTrainingArguments
    from sentence_transformers import losses
    model = SentenceTransformer("intfloat/multilingual-e5-base", device="cuda")
    # Дообучение
    doc = fitz.open(DATA_DIR / "voron-ml-1.pdf")
    text_doc = ""
    for i in range(len(doc)):
        page = doc[i].get_text()
        page = page.replace("-\n", "")
        page = page.replace("\n", " ")
        text_doc += page + " "
    sentences = [i.text for i in sentenize(text_doc)]
    train_res = []
    for i in range(
        0, len(sentences), 8
    ):  # Дедим текст по предложениям, с формулами и сокрещениями могут быть проблемы, хз как победить
        group = sentences[i : i + 8]
        train_res.append(" ".join(group))
    print(sum(len(model.tokenizer.tokenize(chunk)) > 500 for chunk in train_res))
    train_df = Dataset.from_dict({"text": train_res})
    print(train_res[1000:1010])

    def noise_transform(batch, del_ratio=0.6):
        noisy = []
        for i in batch["text"]:
            words = i.split()
            kept = [
                j for j in words if random.random() > del_ratio
            ]  # Созаняем те слова, на итерации которых рандом выкинул числов больше порога

            if not kept and words:
                kept = [random.choice(words)]
            noisy.append(" ".join(kept))
        res = {"noisy": noisy, "text": batch["text"]}
        return res

    train_df.set_transform(
        transform=noise_transform, columns=["text"], output_all_columns=True
    )
    loss = losses.DenoisingAutoEncoderLoss(
        model=model,
        decoder_name_or_path="intfloat/multilingual-e5-base",
        tie_encoder_decoder=True,
    )

    args = SentenceTransformerTrainingArguments(
        output_dir="./tsdae_output",
        num_train_epochs=3,
        per_device_train_batch_size=4,
        learning_rate=10**-5,
        save_strategy="no",
        report_to="none",
    )

    trainer = SentenceTransformerTrainer(
        model=model, args=args, train_dataset=train_df, loss=loss
    )
    print(train_df[0])
    optimizer = trainer.create_optimizer()
    optimizer_param_ids = {
        id(param) for group in optimizer.param_groups for param in group["params"]
    }

    missing = [
        name
        for name, param in loss.decoder.named_parameters()
        if param.requires_grad and id(param) not in optimizer_param_ids
    ]

    print("LR:", [group["lr"] for group in optimizer.param_groups])
    print("Параметров декодера вне оптимизатора:", len(missing))
    print(*missing[:10], sep="\n")
    trainer.train()
    print(trainer.state.log_history)
    model.save_pretrained("./tsdae_model")
    return transformer_encode(q, text, model, max_tokens=500, query_prefix="query: ", passage_prefix="passage: ")


def model2vec(q: list[str], text: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Векторизует вопросы и фрагменты с использованием
    предобученной статической модели potion-multilingual-128M.
    Возвращает: матрицы векторов вопросов и фрагментов.
    q - список вопросов
    text - список фрагментов"""
    from model2vec import StaticModel
    model = StaticModel.from_pretrained("minishlab/potion-multilingual-128M")

    res_text = model.encode(text, batch_size=32)

    res_q = model.encode(q, batch_size=32)

    return res_q, res_text