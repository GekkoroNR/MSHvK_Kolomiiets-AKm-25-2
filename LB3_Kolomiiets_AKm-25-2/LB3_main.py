import pandas as pd
import string
import matplotlib.pyplot as plt
import seaborn as sns
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# Завантаження даних
data = pd.read_csv('spam.csv', encoding='latin-1')

data = data.drop(columns=['Unnamed: 2', 'Unnamed: 3', 'Unnamed: 4'])
data.columns = ['label', 'text']

data.info()
print(data['label'].value_counts(), '\n')


# Обробка тексту
stop_words = set(stopwords.words('english'))
ps = PorterStemmer()

def clean_text(text):

    text = text.lower()
    cleaned = ''

    for char in text:
        if char in string.punctuation or char.isdigit():
            cleaned += ' '
        else:
            cleaned += char
    return ' '.join(cleaned.split())


def remove_stopwords(text):

    words = []
    for word in text.split():
        if word not in stop_words:
            words.append(word)
    return ' '.join(words)


def stem_text(text):

    words = []
    for word in text.split():
        words.append(ps.stem(word))
    return ' '.join(words)


data['clean_text'] = data['text'].apply(clean_text)
data['clean_text'] = data['clean_text'].apply(remove_stopwords)
data['clean_text'] = data['clean_text'].apply(stem_text)

data['class'] = data['label'].map({'ham': 0, 'spam': 1})


# Розподіл вибірок
X = data['clean_text']
y = data['class']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                    random_state=42, stratify=y)
# Векторизація
tfidf = TfidfVectorizer()
X_train = tfidf.fit_transform(X_train)
X_test = tfidf.transform(X_test)

print('Навчальна вибірка:', X_train.shape)
print('Тестова вибірка:', X_test.shape, '\n')


# Навчання моделі
model = MultinomialNB()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)


# Оцінювання моделі
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
report = classification_report(y_test, y_pred, labels=[0, 1], target_names=['Ham', 'Spam'])

print('Accuracy:', round(accuracy * 100, 2), '%')
print('Confusion matrix:')
print(cm, '\n')
print(report, '\n')


# Візуалізація матриці помилок
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Ham', 'Spam'], yticklabels=['Ham', 'Spam'])

plt.xlabel('Прогноз моделі')
plt.ylabel('Реальне значення')
plt.title('Confusion Matrix')
plt.tight_layout()
plt.show()
