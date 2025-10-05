from sklearn.metrics import precision_score, recall_score, f1_score
import json

# path = '../outputs/test_bioasq_nebius_llama33_70b_new01.json'
# data = json.loads(open(path).read())

paths = [
    '../outputs/test_bioasq_gpt_4o_new01.json',
    '../outputs/test_bioasq_gpt_4o_new02.json',
    '../outputs/test_bioasq_claude_3_7_api_new01.json',
    '../outputs/test_bioasq_claude_3_7_api_new02.json',
    '../outputs/test_bioasq_deepseek_deepseek_v3_new01.json',
    '../outputs/test_bioasq_deepseek_deepseek_v3_new02.json',
    '../outputs/test_bioasq_nebius_llama33_70b_new01.json',
    '../outputs/test_bioasq_nebius_llama33_70b_new02.json',
    '../outputs/test_bioasq_nebius_llama31_405b_new01.json',
    '../outputs/test_bioasq_nebius_llama31_405b_new02.json',
    '../outputs/test_bioasq_nebius_qwen25_72b_new01.json',
    '../outputs/test_bioasq_nebius_qwen25_72b_new02.json',
    '../outputs/test_bioasq_nebius_qwen3_235b_new01.json',
    '../outputs/test_bioasq_nebius_qwen3_235b_new02.json',
]
def calculate_statistics(data: list):
    ground_truth = []
    llm_answer = []
    correct_num = 0
    for d in data:
        ground_truth.append(d['answer'])
        llm_answer.append(d['llm_answer'])
        correct_num += int(d['correct'])
    print(f"Stats for: {path[11:]}")
    print(f'Correct num: {correct_num} / {len(data)} = {correct_num / len(data):.4f}')
    print(f'precision_score (macro): {precision_score(ground_truth, llm_answer, average="macro"):.4f}')
    # print(f'Precision weighted: {precision_score(ground_truth, llm_answer, average="weighted"):.4f}')
    print(f'recall_score (macro): {recall_score(ground_truth, llm_answer, average="macro"):.4f}')
    # print(f'Recall weighted: {recall_score(ground_truth, llm_answer, average="weighted"):.4f}')
    print(f'f1_score (macro): {f1_score(ground_truth, llm_answer, average="macro"):.4f}')
    # print(f'F1 weighted:     {f1_score(ground_truth, llm_answer, average="weighted"):.4f}')
    print("------------------------------")
    print("\n")


if __name__ == '__main__':
    for path in paths:
        data = json.loads(open(path).read())
        calculate_statistics(data)