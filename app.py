"""Streamlit interface for the Vorontsov textbook retrieval project."""
from time import perf_counter
import streamlit as st

st.set_page_config(page_title='ML · Учебник', page_icon='📖', layout='centered', initial_sidebar_state='expanded')
st.markdown('''<style>
.block-container {max-width: 860px; padding-top: 2.4rem; padding-bottom: 5rem;}
[data-testid="stSidebar"] {border-right: 1px solid rgba(128,128,128,.18);}
[data-testid="stChatMessage"] {border-radius: 16px; padding: 1rem;}
[data-testid="stChatInput"] {border-radius: 20px;}
[data-testid="stExpander"] {border-radius: 12px;}
[data-testid="stText"] {white-space: pre-wrap; overflow-wrap: anywhere;}
</style>''', unsafe_allow_html=True)
try:
    from src.search_engine import initialize, FRAGMENTS, QUESTIONS, WEIGHTS, MODEL_NAMES
    from src.llm import DEFAULT_URL, validate_url, generate, error_message, sanitize_citations
except ImportError as exc:
    st.error(f'Не установлена зависимость: {exc}. В терминале выполните python -m pip install -r requirements.txt.')
    st.stop()

@st.cache_resource(show_spinner=False, max_entries=1)
def get_engine(force_cpu, data_version):
    return initialize(force_cpu=force_cpu, progress=print)


def clear_history():
    st.session_state.history = []
    st.session_state.pop('example_question', None)


def show_sources(sources):
    st.markdown('**Источники · учебник К. В. Воронцова**')
    for item in sources:
        with st.expander(f"{item['rank']}. Фрагмент №{item['id']}  ·  оценка {item['score']:.4f}"):
            st.markdown('**Краткое содержание**')
            st.text(item['summary'])
            st.markdown('**Полный текст**')
            st.text(item['text'])
    st.caption('Оценки ансамбля стандартизированы; это не вероятности.')


def show_answer(entry):
    if entry.get('search_error'):
        st.error(entry['search_error'])
        return
    if entry.get('answer'):
        st.markdown(entry['answer'])
    elif entry['mode'] == 'Поиск':
        st.markdown('Найдены пять наиболее релевантных фрагментов учебника.')
    if entry.get('generation_error'):
        st.warning(entry['generation_error'] + ' Результаты поиска сохранены.')
    times = f"{entry['mode']} · поиск {entry['search_seconds']:.2f} с · {entry['device'].upper()}"
    if 'generation_seconds' in entry:
        times += f" · генерация {entry['generation_seconds']:.2f} с"
    st.caption(times)
    show_sources(entry['sources'])


st.session_state.setdefault('history', [])
with st.sidebar:
    st.markdown('### ML · Учебник')
    st.caption('Локальная RAG-система')
    st.button('＋ Новый диалог', use_container_width=True, on_click=clear_history)
    st.button('Очистить историю', use_container_width=True, on_click=clear_history)
    st.divider()
    st.markdown('**Генерация ответа**')
    key = st.text_input('API-ключ', type='password', key='api_key', help='Хранится только в текущей сессии. Без ключа работает локальный поиск.')
    model_name = st.text_input('Название LLM', value='gpt-4.1-mini', key='llm_model')
    with st.expander('API-провайдер', expanded=False):
        base_url = st.text_input('Base URL', value=DEFAULT_URL, key='api_url')
        st.caption('При генерации ключ, вопрос и пять фрагментов будут отправлены указанному провайдеру.')
    mode = 'RAG' if key.strip() else 'Поиск'
    st.markdown(f'**Режим: {mode}**')
    if key.strip():
        st.text('API: ' + base_url)
        try:
            validate_url(base_url)
        except ValueError:
            st.warning('Некорректный URL. Локальный поиск всё равно доступен.')
    else:
        st.caption('Вопросы не передаются внешней LLM.')
    st.divider()
    with st.expander('Поисковая система', expanded=True):
        force_cpu = st.checkbox('Использовать CPU', value=False, help='Смена устройства заново инициализирует индекс.')
        st.caption('BM25+ · USER-bge-m3 · multilingual-e5-base')
        status = st.empty()
        technical = st.empty()
        st.caption('Ансамбль без реранкера · топ-5 · глобальная стандартизация по 80 вопросам')
    st.caption('История хранится в текущей сессии браузера. Каждый вопрос обрабатывается независимо.')

st.title('ML · Учебник')
st.caption('Интеллектуальный поиск по учебнику К. В. Воронцова «Математические методы обучения по прецедентам»')
try:
    versions = tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in (FRAGMENTS, QUESTIONS))
    with st.spinner('Подготовка поисковой системы…'):
        status.info('Подготовка моделей и корпуса…')
        engine = get_engine(force_cpu, versions)
    status.success('Модели готовы')
    technical.caption(f'Фрагментов: {len(engine.fragments)} · Устройство: {engine.device.upper()}')
except Exception as exc:
    status.error('Инициализация не выполнена')
    if isinstance(exc, FileNotFoundError):
        st.error(f'Не найден CSV-файл: {exc.filename or str(exc)}. Поместите исходные файлы в папку data/.')
    elif isinstance(exc, ImportError):
        st.error(f'Ошибка зависимости: {exc}. Проверьте requirements.txt и активное окружение.')
    else:
        st.error('Не удалось подготовить модели или корпус. Проверьте CSV, интернет при первой загрузке, зависимости и доступную память. Для повторной попытки можно выбрать CPU.')
        with st.expander('Технические подробности'):
            st.text(f'{type(exc).__name__}: {exc}')
    if st.button('Повторить инициализацию'):
        get_engine.clear()
        st.rerun()
    st.stop()

if not st.session_state.history:
    st.markdown('### Что хотите узнать о машинном обучении?')
    st.write('Задайте вопрос на русском языке. Без API-ключа вы получите пять фрагментов учебника, с ключом — объяснение на их основе и источники.')
    examples = ['Что такое переобучение?', 'Как работает метод опорных векторов?', 'Зачем нужна регуляризация?', 'В чём заключается метод главных компонент?']
    cols = st.columns(2)
    for i, example in enumerate(examples):
        if cols[i % 2].button(example, key=f'example_{i}', use_container_width=True):
            st.session_state.example_question = example

for entry in st.session_state.history:
    with st.chat_message('user'):
        st.text(entry['question'])
    with st.chat_message('assistant'):
        show_answer(entry)

question = st.chat_input('Задайте вопрос по машинному обучению…') or st.session_state.pop('example_question', None)
if question and question.strip():
    question = question.strip()
    entry = {'question': question, 'mode': mode}
    with st.chat_message('user'):
        st.text(question)
    with st.chat_message('assistant'):
        try:
            start = perf_counter()
            with st.spinner('Ищу релевантные фрагменты…'):
                sources = engine.search(question)
            entry.update(sources=sources, search_seconds=perf_counter()-start, device=engine.device)
            technical.caption(f'Фрагментов: {len(engine.fragments)} · Устройство: {engine.device.upper()}')
        except Exception as exc:
            entry['search_error'] = f'Ошибка поиска ({type(exc).__name__}): {exc}'
        if 'sources' in entry and mode == 'RAG':
            start = perf_counter()
            live = st.empty()
            parts = []
            try:
                with st.spinner('Формирую ответ по найденным источникам…'):
                    for token in generate(question, sources, key.strip(), model_name, base_url):
                        parts.append(token)
                        live.markdown(sanitize_citations(''.join(parts), sources) + ' ▌')
                answer = ''.join(parts).strip()
                if not answer:
                    raise RuntimeError('Empty response')
                entry['answer'] = sanitize_citations(answer, sources)
            except Exception as exc:
                entry['generation_error'] = error_message(exc)
            finally:
                live.empty()
                entry['generation_seconds'] = perf_counter()-start
        st.session_state.history.append(entry)
        show_answer(entry)


