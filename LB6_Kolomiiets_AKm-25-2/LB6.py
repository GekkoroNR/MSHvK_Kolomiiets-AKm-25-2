import ollama
from sympy import content

models = ['gemma3:4b', 'qwen2.5vl:3b']

question = 'Що таке багатофакторна автентифікація?'
chat_question_1 = 'Що таке шифрування?'
chat_question_2 = 'Наведи приклад його використання в AD DS'
image_question = 'Визнач значення кожного стовпчика діаграми. Яке значення найбільше?'

image_file = 'chart.png'


results = {}
chat_results = {}
image_results = {}
time_results = {}


# Метод generate

for model in models:
    print('generate:', model)
    result = ollama.generate(model=model, prompt=question)
    results[model] = result['response']

    time_results[model] = {}
    time_results[model]['generate'] = result['total_duration'] / 1000000000

    print(question)
    print(model, '\n', results[model])

# Метод chat

for model in models:
    print('chat:', model)

    messages = [
        {'role': 'user', 'content': chat_question_1}
    ]

    result = ollama.chat(model=model, messages=messages)
    answer_1 = result['message']['content']
    time_1 = result['total_duration'] / 1000000000

    messages.append({'role': 'assistant', 'content': answer_1})
    messages.append({'role': 'user', 'content': chat_question_2})

    result = ollama.chat(model=model, messages=messages)
    answer_2 = result['message']['content']
    time_2 = result['total_duration'] / 1000000000

    chat_results[model] = [answer_1, answer_2]
    time_results[model]['chat'] = time_1 + time_2

    for message in messages:
        print('\n', message['role'],':', message['content'], '\n')
# Мультимодальний chat

for model in models:
    print('multimodal:', model)

    messages = [
        {'role': 'user',
         'content': image_question,
         'images': [image_file]}
    ]

    result = ollama.chat(model=model, messages=messages)

    image_results[model] = result['message']['content']
    time_results[model]['multimodal'] = result['total_duration'] / 1000000000
    for message in messages:
        print('\n', message['role'],':', message['content'], '\n')

# Запис результатів у файли

for model in models:

    file_name = model.replace(':', '_') + '.txt'

    with open(file_name, 'w', encoding='utf-8') as file:

        file.write('Модель: ' + model + '\n\n')

        file.write('GENERATE\n')
        file.write(question + '\n')
        file.write(results[model] + '\n\n')

        file.write('CHAT\n')
        file.write(chat_question_1 + '\n')
        file.write(chat_results[model][0] + '\n\n')

        file.write(chat_question_2 + '\n')
        file.write(chat_results[model][1] + '\n\n')

        file.write('MULTIMODAL CHAT\n')
        file.write(image_question + '\n')
        file.write(image_results[model] + '\n\n')

        file.write('ЧАС ВИКОНАННЯ\n')

        for method in time_results[model].keys():
            work_time = round(time_results[model][method], 2)
            file.write(method + ': ' + str(work_time) + ' с\n')

    print('Файл створено:', file_name)


# Виведення часу виконання
for model in models:

    print('\nМодель:', model)

    for method in time_results[model].keys():
        print(method, round(time_results[model][method], 2), 'с')
