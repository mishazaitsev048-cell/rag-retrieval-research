"""Offline checks; fake encoders, real BM25/morphology if installed."""
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import hashlib
import json
import numpy as np
import pandas as pd

# Minimal dependency doubles only when the environment lacks the packages.
if importlib.util.find_spec('pymorphy3') is None:
    module = types.ModuleType('pymorphy3')
    module.MorphAnalyzer = lambda: types.SimpleNamespace(parse=lambda word: [types.SimpleNamespace(normal_form=word.lower(), tag=types.SimpleNamespace(POS='NOUN'))])
    sys.modules['pymorphy3'] = module
if importlib.util.find_spec('rank_bm25') is None:
    module = types.ModuleType('rank_bm25')
    class FakeBM25:
        def __init__(self, corpus, **kwargs): self.corpus = corpus
        def get_scores(self, words): return np.array([sum(doc.count(word) for word in words) for doc in self.corpus], dtype=float)
    module.BM25Plus = module.BM25Okapi = FakeBM25
    sys.modules['rank_bm25'] = module

from src.search_engine import SearchEngine, WEIGHTS, load_data
from src.ensemble import ansombl_mean
from src.llm import messages, sanitize_citations, generate, error_message, validate_url

class FakeEncoder:
    def __init__(self):
        self.tokenizer = types.SimpleNamespace(tokenize=str.split, convert_tokens_to_string=lambda x: ' '.join(x))
        self.calls = []
    def encode(self, texts, **kwargs):
        self.calls.append(list(texts))
        vectors = np.array([list(hashlib.sha256(text.encode()).digest()[:8]) for text in texts], dtype=float)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fragments = pd.DataFrame({'ID_фрагмента': range(1,255), 'Краткое_содержание': [f'тема {i}' for i in range(1,255)], 'Текст_фрагмента': [f'текст тема {i}' for i in range(1,255)]})
        cls.calibration = pd.DataFrame({'Вопрос': [f'тема {i}' for i in range(1,81)]})
        cls.bge, cls.e5 = FakeEncoder(), FakeEncoder()
        cls.engine = SearchEngine(cls.fragments, cls.calibration, cls.bge, cls.e5)

    def test_data_validation(self):
        with TemporaryDirectory() as d:
            f, q = Path(d)/'f.csv', Path(d)/'q.csv'
            self.fragments.to_csv(f,index=False)
            pd.DataFrame({'Вопрос': [f'тема {i}' for i in range(100)]}).to_csv(q,index=False)
            corpus, train = load_data(f,q)
            self.assertEqual(len(train),80)
            self.assertEqual(len(corpus),254)
            self.fragments.iloc[::-1].to_csv(f,index=False)
            with self.assertRaises(ValueError): load_data(f,q)
            self.fragments.to_csv(f,index=False)
            with self.assertRaises(FileNotFoundError): load_data(f,q.with_name('missing.csv'))

    def test_search_reuses_models(self):
        engine = self.engine
        a,b = len(self.bge.calls),len(self.e5.calls)
        corp = [id(m.text) for m in engine.models[1:]]
        stats = engine.normalization.copy()
        self.assertIs(engine.models[1].param['model'],engine.models[2].param['model'])
        for question in ('тема 17','тема 39'):
            result = engine.search(question)
            self.assertEqual(len(result),5)
            self.assertEqual(len({s['id'] for s in result}),5)
            matrix = np.average([(m.cos_like-mean)/std for m,(mean,std) in zip(engine.models,stats)], axis=0, weights=WEIGHTS)
            expected = np.argsort(matrix,axis=1)[:,::-1][0,:5]
            self.assertEqual([x['id'] for x in result],list(expected+1))
            for x in result:
                self.assertEqual(x['text'],self.fragments.iloc[x['id']-1]['Текст_фрагмента'])
                self.assertAlmostEqual(x['score'],matrix[0,x['id']-1])
        self.assertEqual(len(self.bge.calls)-a,2)
        self.assertEqual(len(self.e5.calls)-b,2)
        self.assertEqual(corp,[id(m.text) for m in engine.models[1:]])
        self.assertEqual(stats,engine.normalization)
        self.assertTrue(all(x[0].startswith('query: ') for x in self.e5.calls[-2:]))
        with self.assertRaises(ValueError): engine.search('  ')

    def test_legacy_ensemble(self):
        models = [types.SimpleNamespace(cos_like=np.array([[1.,2.,3.]])),types.SimpleNamespace(cos_like=np.array([[3.,1.,2.]]))]
        e = ansombl_mean(models, koefs=[.9,.3])
        idx=e.weight_means()[0]
        raw=np.average([(m.cos_like-m.cos_like.mean())/m.cos_like.std() for m in models],axis=0,weights=[.9,.3])
        np.testing.assert_allclose(e.cos_like,raw)
        np.testing.assert_array_equal(idx,np.argsort(raw,axis=1)[:,::-1][0]+1)
        ansombl_mean(models).weight_means()

    def test_api(self):
        sources=[{'id':i,'text':f'full {i}'} for i in range(1,6)]
        data=json.loads(messages('question',sources)[1]['content'])
        self.assertEqual(data['fragments'],sources)
        self.assertEqual(sanitize_citations('[ID: 1] [ID: 99]',sources),'[ID: 1] [неподтверждённая ссылка удалена]')
        self.assertIn('401', error_message(types.SimpleNamespace(status_code=401)))
        self.assertIn('квота', error_message(types.SimpleNamespace(status_code=429,code='insufficient_quota')))
        with self.assertRaises(ValueError): validate_url('http://external.example')
        self.assertEqual(validate_url('http://localhost:8000/v1/'),'http://localhost:8000/v1')
        from unittest.mock import MagicMock
        fake=MagicMock()
        client=fake.return_value.__enter__.return_value
        stream=client.chat.completions.create.return_value.__enter__.return_value
        stream.__iter__.return_value=iter([types.SimpleNamespace(choices=[types.SimpleNamespace(delta=types.SimpleNamespace(content='Ответ'))])])
        with patch.dict(sys.modules, {'openai': types.SimpleNamespace(OpenAI=fake)}):
            self.assertEqual(list(generate('question',sources,'test-key','test-model','https://api.example/v1')),['Ответ'])
        self.assertEqual(client.chat.completions.create.call_args.kwargs['messages'],messages('question',sources))
        self.assertTrue(client.chat.completions.create.call_args.kwargs['stream'])

if __name__ == '__main__': unittest.main()
