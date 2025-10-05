from utils import semantic_search, fulltext_search
import json
from copy import deepcopy
from multi_thread_workers import map_infinite_retry
from wordfreq import word_frequency

ALLOWED_CHARACTERS = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_'
THRESHOLD = 5e-6
SECOND_THRESHOLD = 3e-6

DATA = json.loads(open('bioasq_embeddings.json', 'r').read())


def format_text(text: str):
    text = list(text)
    for i in range(len(text)):
        if text[i] not in ALLOWED_CHARACTERS:
            text[i] = ' '
    text = ''.join(text).strip()
    text = text.replace(' - ', ' ').replace(' -- ', ' ')
    prev = text.replace('  ', ' ')
    while prev != text:
        prev = text
        text = text.replace('  ', ' ')
    return text


def extract_keywords(text: str) -> str:
    text = format_text(text)
    words = text.split(' ')
    keywords = {}
    keywords_score = {}
    num = 0
    for w in words:
        if word_frequency(w, 'en') < THRESHOLD:
            if (w not in keywords):
                keywords[w] = num
                keywords_score[w] = word_frequency(w, 'en')
                num += 1
    if (len(keywords) == 0):
        keywords['default'] = 0
    if (len(keywords) <= 3):
        return ' '.join(list(keywords))
    keywords_list = list(keywords)
    keywords_sorted = sorted(keywords_list, key=lambda x: keywords_score[x])
    new_keywords = keywords_sorted[:3]
    for i in range(3, 6):
        if (i >= len(keywords_sorted)):
            break
        if (keywords_score[keywords_sorted[i]] > SECOND_THRESHOLD):
            break
        new_keywords.append(keywords_sorted[i])
    new_keywords.sort(key=lambda x: keywords[x])
    return ' '.join(new_keywords)
    

def text_embedding(data):
    name = f'{dir}/{data["id"]}.txt'
    try:
        with open(name, 'r') as f:
            return json.loads(f.read())
    except:
        pass
    data = deepcopy(data)
    query = data['question']
    res = semantic_search(query, 10)
    data['embedding_result'] = json.dumps(res, ensure_ascii=False)
    with open(name, 'w') as f:
        f.write(json.dumps(data, ensure_ascii=False, indent=2))
    return data


def keyword_search(data):
    name = f'{dir}/{data["id"]}.txt'
    try:
        with open(name, 'r') as f:
            return json.loads(f.read())
    except:
        pass
    data = deepcopy(data)
    query = data['question']
    keywords = extract_keywords(query)
    try:
        res = fulltext_search(keywords, 10)
    except:
        print(keywords)
        raise
    data['keyword_result'] = res
    with open(name, 'w') as f:
        f.write(json.dumps(data, ensure_ascii=False, indent=2))
    return data


dir = 'bioasq_keyword_tmp'
results = map_infinite_retry(keyword_search, DATA, max_workers=15, print_progress=True)
open('bioasq_keyword.json', 'w').write(json.dumps(results, ensure_ascii=False, indent=2))
