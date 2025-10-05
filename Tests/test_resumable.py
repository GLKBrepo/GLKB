import json
from ai_assistant import chat_one_round
import time
from multi_thread_workers import map_infinite_retry
from llm import *
from config import LOG_PATH
from utils import FunctionPool, set_function_pool
from copy import deepcopy
import os
import random
random.seed(1246)
from _thread import start_new_thread
import sys

FUNC_CALL_THREADS = 15
function_pool = FunctionPool(FUNC_CALL_THREADS)
set_function_pool(function_pool)


def to_4_digits(num: int):
    num = str(num)
    return '0' * (4 - len(num)) + num


def process_question(question: str, llm_pool: LlmPool):
    history, answer = chat_one_round([], question, llm_pool)
    return {'chat_history': history, 'final_answer': answer}


def check_format_pubmed_qa(response: str) -> str:
    response = response.upper()
    if ('YES' in response):
        assert ('NO' not in response and 'MAYBE' not in response), f"Format error: contain more than one of YES, NO, MAYBE"
        return 'YES'
    if ('NO' in response):
        assert ('YES' not in response and 'MAYBE' not in response), f"Format error: contain more than one of YES, NO, MAYBE"
        return 'NO'
    if ('MAYBE' in response):
        assert ('YES' not in response and 'NO' not in response), f"Format error: contain more than one of YES, NO, MAYBE"
        return 'MAYBE'
    assert (False), f"Format error: not contain YES, NO, MAYBE"


def test_pubmed_qa(input: dict, llm_pool: LlmPool) -> dict:
    result = deepcopy(input)
    question = 'Please answer the following question, using "yes", "no", or "maybe".\nOnly answer "maybe" if really necessary. In most cases, you should not answer "maybe".\nONLY ANSWER "maybe" if you are really unsure about the question. IF YOU HAVE ANY TENDENCY to "yes" or "no", please answer "yes" or "no", not "maybe".\nIn your final output, you should only include one word, and should be one of "YES", "NO", or "MAYBE", in upper case.\n\n' + input['question']
    response = process_question(question, llm_pool)
    answer = check_format_pubmed_qa(response['final_answer']).lower()
    result['llm_answer'] = answer
    result['llm_response'] = response['final_answer']
    result['correct'] = (result['llm_answer'] == result['answer'])
    result['llm_chat_history'] = response['chat_history']
    return result


def test_pubmed_qa_deepseek(input: dict, llm_pool: LlmPool) -> dict:
    result = deepcopy(input)
    question = 'Please answer the following question, using "yes", "no", or "maybe".\nOnly answer "maybe" if really necessary.\nNote:\n1. In most cases, you should not answer "maybe".\n2. ONLY ANSWER "maybe" if you are really unsure about the question. IF YOU HAVE ANY TENDENCY to "yes" or "no", please answer "yes" or "no", not "maybe". The possibility of "maybe" in ground truth is LESS THAN 5%.\n3. In your final output, you should only include one word, and should be one of "YES", "NO", or "MAYBE", in upper case.\n4. You must call functions in GLKB. You are not allowed to answer user\'s question directly without calling functions.\n\n' + input['question']
    response = process_question(question, llm_pool)
    answer = check_format_pubmed_qa(response['final_answer']).lower()
    result['llm_answer'] = answer
    result['llm_response'] = response['final_answer']
    result['correct'] = (result['llm_answer'] == result['answer'])
    result['llm_chat_history'] = response['chat_history']
    return result


def check_format_pubmed_qa_large(response: str) -> str:
    response = response.upper()
    if ('YES' in response):
        assert ('NO' not in response), f"Format error: contain more than one of YES, NO"
        return 'YES'
    if ('NO' in response):
        assert ('YES' not in response ), f"Format error: contain more than one of YES"
        return 'NO'
    assert (False), f"Format error: not contain YES, NO"


def test_pubmed_qa_large(input: dict, llm_pool: LlmPool) -> dict:
    result = deepcopy(input)
    question = 'Please answer the following question, using "yes", or "no".\nIn your final output, you should only include one word, and should be one of "YES", or "NO", in upper case.\n\n' + input['question']
    response = process_question(question, llm_pool)
    answer = check_format_pubmed_qa_large(response['final_answer']).lower()
    result['llm_answer'] = answer
    result['llm_response'] = response['final_answer']
    result['correct'] = (result['llm_answer'] == result['answer'])
    result['llm_chat_history'] = response['chat_history']
    return result


check_format_bioasq = check_format_pubmed_qa_large

def test_bioasq(input: dict, llm_pool: LlmPool) -> dict:
    result = deepcopy(input)
    question = 'Please answer the following question, using "yes", or "no".\nIn your final output, you should only include one word, and should be one of "YES", or "NO", in upper case.\n\n' + input['question']
    response = process_question(question, llm_pool)
    answer = check_format_bioasq(response['final_answer']).lower()
    result['llm_answer'] = answer
    result['llm_response'] = response['final_answer']
    result['correct'] = (result['llm_answer'] == result['answer'])
    result['llm_chat_history'] = response['chat_history']
    return result


def test_bioasq_deepseek(input: dict, llm_pool: LlmPool) -> dict:
    result = deepcopy(input)
    question = 'Please answer the following question, using "yes", or "no".\nIn your final output, you should only include one word, and should be one of "YES", or "NO", in upper case.\nYou must call functions in GLKB. You are not allowed to answer user\'s question directly without calling functions.\n\n' + input['question']
    response = process_question(question, llm_pool)
    answer = check_format_bioasq(response['final_answer']).lower()
    result['llm_answer'] = answer
    result['llm_response'] = response['final_answer']
    result['correct'] = (result['llm_answer'] == result['answer'])
    result['llm_chat_history'] = response['chat_history']
    return result


def test_1():
    DATA = json.loads(open('../bioasq_618.json').read())
    choice_to_answer = {'A': 'yes', 'B': 'no'}
    DATA = [{'question': d["question"], 'answer': choice_to_answer[d['answer']]} for d in DATA]
    # random.shuffle(DATA)
    # DATA = DATA[:100]
    num = len(DATA)
    LLM_FUNC = 'grok_3_api_openai'
    LLM_THREADS = 5
    TEST_FUNC = 'test_bioasq'
    MAX_WAITING_NUM = 5
    ID = 'new01'
    llm_pool = LlmPool(eval(LLM_FUNC), LLM_THREADS, f'{LOG_PATH}/llm_{TEST_FUNC}_{LLM_FUNC}_{ID}.txt',
                    0.6, 1.0, 1000, True)
    result_path = f'{LOG_PATH}/{TEST_FUNC}_{LLM_FUNC}_{ID}.json'
    log_dir = f'{LOG_PATH}/{TEST_FUNC}_{LLM_FUNC}_{ID}/'
    os.makedirs(log_dir, exist_ok=True)

    def run_one_test(data: tuple[int, dict]) -> dict:
        index, input = data
        output_path = f'{log_dir}/{to_4_digits(index)}.json'
        try:
            with open(output_path, 'r') as f:
                result = json.loads(f.read())
                return result
        except:
            pass
        result = TEST_FUNC(input, llm_pool)
        with open(output_path, 'w') as f:
            f.write(json.dumps(result, indent=2, ensure_ascii=False))
        return result

    def run_tests():
        inputs = [(i, DATA[i]) for i in range(num)]
        results = map_infinite_retry(run_one_test, inputs, max_workers=MAX_WAITING_NUM, print_progress=True)
        with open(result_path, 'w') as f:
            f.write(json.dumps(results, indent=2, ensure_ascii=False))

    TEST_FUNC = eval(TEST_FUNC)
    run_tests()


def test_2():
    DATA = json.loads(open('../pubmedqa.json').read())
    DATA = [{'id': id, 'question': DATA[id]["QUESTION"], 'answer': DATA[id]['final_decision']} for id in DATA]
    # random.shuffle(DATA)
    # DATA = DATA[:100]
    num = len(DATA)
    LLM_FUNC = sys.argv[1]
    LLM_THREADS = 3
    TEST_FUNC = 'test_pubmed_qa'
    MAX_WAITING_NUM = 3
    ID = int(sys.argv[2])
    llm_pool = LlmPool(eval(LLM_FUNC), LLM_THREADS, f'{LOG_PATH}/llm_{TEST_FUNC}_{LLM_FUNC}_{ID}.txt',
                    0.6, 1.0, 4000, True)
    result_path = f'{LOG_PATH}/{TEST_FUNC}_{LLM_FUNC}_{ID}.json'
    log_dir = f'{LOG_PATH}/{TEST_FUNC}_{LLM_FUNC}_{ID}/'
    os.makedirs(log_dir, exist_ok=True)

    def run_one_test(data: tuple[int, dict]) -> dict:
        index, input = data
        output_path = f'{log_dir}/{to_4_digits(index)}.json'
        try:
            with open(output_path, 'r') as f:
                result = json.loads(f.read())
                return result
        except:
            pass
        result = TEST_FUNC(input, llm_pool)
        with open(output_path, 'w') as f:
            f.write(json.dumps(result, indent=2, ensure_ascii=False))
        return result

    def run_tests():
        inputs = [(i, DATA[i]) for i in range(num)]
        results = map_infinite_retry(run_one_test, inputs, max_workers=MAX_WAITING_NUM, print_progress=True)
        with open(result_path, 'w') as f:
            f.write(json.dumps(results, indent=2, ensure_ascii=False))

    TEST_FUNC = eval(TEST_FUNC)
    run_tests()


def test_3():
    DATA = json.loads(open('../pubmedqa_large.json').read())
    DATA = [{'id': id, 'question': DATA[id]["QUESTION"], 'answer': DATA[id]['final_decision']} for id in DATA]
    # random.shuffle(DATA)
    # DATA = DATA[:100]
    num = len(DATA)
    LLM_FUNC = 'nebius_llama33_70b'
    LLM_THREADS = 20
    TEST_FUNC = 'test_pubmed_qa_large'
    MAX_WAITING_NUM = 20
    ID = 1
    llm_pool = LlmPool(eval(LLM_FUNC), LLM_THREADS, f'{LOG_PATH}/llm_{TEST_FUNC}_{LLM_FUNC}_{ID}.txt',
                    0.6, 1.0, 4000, True)
    result_path = f'{LOG_PATH}/{TEST_FUNC}_{LLM_FUNC}_{ID}.json'
    log_dir = f'{LOG_PATH}/{TEST_FUNC}_{LLM_FUNC}_{ID}/'
    os.makedirs(log_dir, exist_ok=True)

    def run_one_test(data: tuple[int, dict]) -> dict:
        index, input = data
        output_path = f'{log_dir}/{to_4_digits(index)}.json'
        try:
            with open(output_path, 'r') as f:
                result = json.loads(f.read())
                return result
        except:
            pass
        result = TEST_FUNC(input, llm_pool)
        with open(output_path, 'w') as f:
            f.write(json.dumps(result, indent=2, ensure_ascii=False))
        return result

    def run_tests():
        inputs = [(i, DATA[i]) for i in range(num)]
        results = map_infinite_retry(run_one_test, inputs, max_workers=MAX_WAITING_NUM, print_progress=True)
        with open(result_path, 'w') as f:
            f.write(json.dumps(results, indent=2, ensure_ascii=False))

    TEST_FUNC = eval(TEST_FUNC)
    run_tests()


def test_4():
    DATA = json.loads(open('../pubmedqa_large.json').read())
    DATA = [{'id': id, 'question': DATA[id]["QUESTION"], 'answer': DATA[id]['final_decision']} for id in DATA]
    # random.shuffle(DATA)
    # DATA = DATA[:100]
    num = len(DATA)
    LLM_FUNC = 'nebius_llama33_70b'
    LLM_THREADS = 100
    TEST_FUNC = 'test_pubmed_qa'
    MAX_WAITING_NUM = 100
    ID = 1
    llm_pool = LlmPool(eval(LLM_FUNC), LLM_THREADS, f'{LOG_PATH}/llm_{TEST_FUNC}_{LLM_FUNC}_{ID}.txt',
                    0.6, 1.0, 4000, True)
    result_path = f'{LOG_PATH}/{TEST_FUNC}_{LLM_FUNC}_{ID}.json'
    log_dir = f'{LOG_PATH}/{TEST_FUNC}_{LLM_FUNC}_{ID}/'
    os.makedirs(log_dir, exist_ok=True)

    def run_one_test(data: tuple[int, dict]) -> dict:
        index, input = data
        output_path = f'{log_dir}/{to_4_digits(index)}.json'
        try:
            with open(output_path, 'r') as f:
                result = json.loads(f.read())
                return result
        except:
            pass
        result = TEST_FUNC(input, llm_pool)
        with open(output_path, 'w') as f:
            f.write(json.dumps(result, indent=2, ensure_ascii=False))
        return result

    def run_tests():
        inputs = [(i, DATA[i]) for i in range(num)]
        results = map_infinite_retry(run_one_test, inputs, max_workers=MAX_WAITING_NUM, print_progress=True)
        with open(result_path, 'w') as f:
            f.write(json.dumps(results, indent=2, ensure_ascii=False))

    TEST_FUNC = eval(TEST_FUNC)
    run_tests()


def test_5():
    DATA = json.loads(open('../pubmedqa_large.json').read())
    DATA = [{'id': id, 'question': DATA[id]["QUESTION"], 'answer': DATA[id]['final_decision']} for id in DATA]
    # random.shuffle(DATA)
    # DATA = DATA[:100]
    num = len(DATA)
    LLM_FUNC = 'nebius_llama31_405b'
    LLM_THREADS = 50
    TEST_FUNC = 'test_pubmed_qa_large'
    MAX_WAITING_NUM = 50
    ID = 1
    llm_pool = LlmPool(eval(LLM_FUNC), LLM_THREADS, f'{LOG_PATH}/llm_{TEST_FUNC}_{LLM_FUNC}_{ID}.txt',
                    0.6, 1.0, 4000, True)
    result_path = f'{LOG_PATH}/{TEST_FUNC}_{LLM_FUNC}_{ID}.json'
    log_dir = f'{LOG_PATH}/{TEST_FUNC}_{LLM_FUNC}_{ID}/'
    os.makedirs(log_dir, exist_ok=True)

    def run_one_test(data: tuple[int, dict]) -> dict:
        index, input = data
        output_path = f'{log_dir}/{to_4_digits(index)}.json'
        try:
            with open(output_path, 'r') as f:
                result = json.loads(f.read())
                return result
        except:
            pass
        result = TEST_FUNC(input, llm_pool)
        with open(output_path, 'w') as f:
            f.write(json.dumps(result, indent=2, ensure_ascii=False))
        return result

    def run_tests():
        inputs = [(i, DATA[i]) for i in range(num)]
        results = map_infinite_retry(run_one_test, inputs, max_workers=MAX_WAITING_NUM, print_progress=True)
        with open(result_path, 'w') as f:
            f.write(json.dumps(results, indent=2, ensure_ascii=False))

    TEST_FUNC = eval(TEST_FUNC)
    run_tests()


if __name__ == "__main__":
    #start_new_thread(test_1, ())
    # start_new_thread(test_2, ())
    # # start_new_thread(test_3, ())
    # # start_new_thread(test_4, ())
    # # start_new_thread(test_5, ())
    # while True:
    #     time.sleep(10)
    
    test_2()
