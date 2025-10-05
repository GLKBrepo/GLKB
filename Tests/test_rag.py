import traceback
import json
from llm import *
from copy import deepcopy
from multi_thread_workers import map_infinite_retry
import random
random.seed(1246)


PROMPT = '''
Task: answer the following question, using "yes", "no", or "maybe", with the given materials.
You need to first make a draft and analyze the question, and then answer.
Only answer "maybe" if really necessary. In most cases, you should not answer "maybe".

Output format:
A json string, with 2 keys: "draft" and "answer".
The value of "draft" should be a string.
The value of "answer" should be a string, and its value can only be "yes", "maybe", or "no".

Please output the json string directly, without any other explanations.
'''[1:-1]


PROMPT_2 = '''
Task: answer the following question, using "yes", or "no".
You need to first make a draft and analyze the question, and then answer.

Output format:
A json string, with 2 keys: "draft" and "answer".
The value of "draft" should be a string.
The value of "answer" should be a string, and its value can only be "yes", or "no".

Please output the json string directly, without any other explanations.
'''[1:-1]


data = json.loads(open('bioasq_keyword.json').read())
LLM_FUNC = nebius_qwen25_72b
OUTPUT_PATH = '../outputs/bioasq_rag_qwen25_final_3.json'
NUM_WORKERS = 300

# random.shuffle(data)
# data = data[:100]


def check_format(response: str) -> tuple[bool, str]:
    try:
        response = json.loads(response, strict=False)
        assert (type(response) == dict)
        assert ('draft' in response and 'answer' in response)
        assert (type(response['draft']) == str and type(response['answer']) == str)
        assert (response['answer'] in ['yes', 'maybe', 'no'])
        return (True, '')
    except:
        err_msg = traceback.format_exc()
        return (False, err_msg)


def check_format_2(response: str) -> tuple[bool, str]:
    try:
        response = json.loads(response, strict=False)
        assert (type(response) == dict)
        assert ('draft' in response and 'answer' in response)
        assert (type(response['draft']) == str and type(response['answer']) == str)
        assert (response['answer'] in ['yes', 'no'])
        return (True, '')
    except:
        err_msg = traceback.format_exc()
        return (False, err_msg)


def process_one_question(input: dict) -> dict:
    result = deepcopy(input)
    user_message = f"Question:\n{input['question']}\n\n\nMaterials:\n{input['embedding_result']}\n{input['keyword_result']}"
    # if (random.randint(1, 100) <= 50):
    #     # 65 for gpt4o
    #     user_message = f"Question:\n{input['question']}\n\n\nMaterials:\n{input['embedding_result']}"
    # else:
    #     user_message = f"Question:\n{input['question']}\n\n\nMaterials:\n{input['keyword_result']}"
    response = LLM_FUNC(PROMPT_2, messages=[{'role': 'user', 'content': user_message}], temperature=0.2, top_p=1.0, max_tokens=2000, json_output=True)[0]
    assert (check_format_2(response)[0])
    response_json = json.loads(response, strict=False)
    result['llm_answer'] = response_json['answer']
    result['llm_response'] = response
    result['correct'] = (result['llm_answer'] == result['answer'])
    return result


def run_pubmedqa_test():
    results = map_infinite_retry(process_one_question, data, max_workers=NUM_WORKERS, print_progress=True)
    open(OUTPUT_PATH, 'w').write(json.dumps(results, indent=2, ensure_ascii=False))
    correct_num = sum([1 if result['correct'] else 0 for result in results])
    total_num = len(results)
    print(f'Correct: {correct_num} / {total_num}')


if __name__ == '__main__':
    run_pubmedqa_test()
