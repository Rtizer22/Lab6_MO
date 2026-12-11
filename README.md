<b><h1>Лабораторная работа №6</b></h1>
<h2>ДЕРЕВЬЯ РЕШЕНИЙ И АНСАМБЛЕВЫЕ МЕТОДЫ</h2>
Свой вариант.
Ссылка на датасет: https://github.com/Shikhadubey123/Breast-Cancer-Wisconsin-Diagnostic-R-Language/blob/master/Breast%20Cancer%20Dataset.csv

<h3>АННОТАЦИЯ</h3>
Нужно было освоить построение и визуализацию деревьев решений, применить ансамблевых методов классификации, провести разведочный анализ
данных, предобработку, кросс-валидацию, оценку качества моделей и интерпретацию полученных результатов. 
В ходе лабораторной работы изучены деревья решений и ансамблевые методы классификации. 
<br>Проведен первичный анализ набора Breast Cancer Wisconsin (Diagnostic), выполнены проверка пропусков, 
анализ распределения классов и разведочный анализ признаков. Данные разделены на обучающую и тестовую выборки 
с сохранением пропорций классов.

<h3>ОПИСАНИЕ НАБОРА ДАННЫХ</h3>
Для выполнения аналитического проекта выбран общедоступный набор данных 
Breast Cancer Wisconsin (Diagnostic) из репозитория UCI Machine Learning Repository.
Целевая переменная - диагноз: доброкачественное или злокачественное образование. Положительным классом в работе 
считается злокачественное образование.

<h3>УСТАНОВКА И ЗАПУСК</h3>
Команда из двух участников

<h3>ОБРАБОТКА ДАННЫХ</h3>
(этапы 0–2) – пропуски, дисбаланс, split до
препроцессинга, Pipeline 

<h3>ДЕРЕВО РЕШЕНИЙ</h3>
(этап 3) – визуализация, матрица ошибок, gini и/или
entropy, IG, переобучение глубокого дерева

<img width="1366" height="663" alt="Figure_1" src="https://github.com/user-attachments/assets/52c00999-26f1-4299-bda5-5d79dfae0a36" />
<img width="500" height="400" alt="Figure_1" src="https://github.com/user-attachments/assets/9f390cf1-36e5-4d0c-898a-78956a0eef89" />
<img width="500" height="400" alt="Figure_1" src="https://github.com/user-attachments/assets/c2ef930c-6748-4ba2-93cb-e57e453d35e2" />
<img width="500" height="400" alt="Figure_1" src="https://github.com/user-attachments/assets/b4c5a446-b05e-4a03-bea0-be91bbc3354a" />
<img width="258" height="71" alt="image" src="https://github.com/user-attachments/assets/6c1f3c6a-a812-447a-abb7-dc38e1f3f8b1" />

<h3>СРАВНЕНИЕ С АНСАМБЛЯМИ</h3>
(этапы 4–6) таблица: модель | CV ROC-AUC
| OOB ROC-AUC | Test ROC-AUC | Test F1 | Test Recall. Лучшая модель
выделена. Voting/Stacking – отдельная строка 
<img width="589" height="111" alt="image" src="https://github.com/user-attachments/assets/4de8a540-b0a1-423b-a5ee-0d44a11e6e04" />
<img width="252" height="279" alt="image" src="https://github.com/user-attachments/assets/7f2734e3-d414-49c0-b283-32c1f0e55bab" />


<h3>ИНТЕРПРЕТАЦИЯ</h3>
(этап 5) — 3–5 предложения

<h3>ОГРАНИЧЕНИЯ И РАЗВИТИЕ</h3>
что не учли, что бы сделали в продакшене
