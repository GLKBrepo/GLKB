import os
import json

path = '../outputs/test_bioasq_deepseek_deepseek_v3_new01'

files = os.listdir(path)
files = [f for f in files if f.endswith('.json')]

num = 0
correct_num = 0
for f in files:
    text = open(f'{path}/{f}').read()
    if 1:
        num += 1
        data = json.loads(text)
        if (data['correct']):
            correct_num += 1
print(num)
print(correct_num)