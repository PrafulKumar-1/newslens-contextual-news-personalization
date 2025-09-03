import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from datetime import datetime, timedelta
import nltk

# Download necessary NLTK data (only needs to be done once)
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

# 1. Data Simulation
# Simulate a small dataset of news articles
articles_data = {
    'article_id': [1, 2, 3, 4, 5],
    'title': ['Tech Giant Unveils New Smartphone', 'Local Bakery Wins National Award', 'Stock Market Reaches Record High', 'New Study on Climate Change Impact', 'City Council Approves New Housing Project'],
    'content': [
        'The tech company announced its latest smartphone with advanced features.',
        'A local bakery has won a national award for its delicious pastries.',
        'The stock market has reached a new record high, driven by tech stocks.',
        'A new study highlights the impact of climate change on coastal regions.',
        'The city council has approved a new housing project to address the housing shortage.'
    ],
    'category': ['Technology', 'Business', 'Finance', 'Science', 'Politics'],
    'published_date': [datetime(2024, 1, 20), datetime(2024, 1, 21), datetime(2024, 1, 22), datetime(2024, 1, 23), datetime(2024, 1, 24)]
}
articles_df = pd.DataFrame(articles_data)

# Simulate a user's history
user_history_data = {
    'user_id': [1, 1, 1],
    'article_id': [1, 3, 5], # User has read articles related to Tech, Finance, and Politics
    'timestamp': [datetime(2024, 1, 25), datetime(2024, 1, 26), datetime(2024, 1, 27)]
}
user_history_df = pd.DataFrame(user_history_data)

# Simulate current trending topics
trending_topics = ['Artificial Intelligence', 'Electric Vehicles', 'Inflation']

# 2. Preprocessing
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    text = text.lower()
    tokens = word_tokenize(text)
    tokens = [w for w in tokens if not w in stop_words and w.isalnum()]
    return ' '.join(tokens)

articles_df['processed_content'] = articles_df['content'].apply(preprocess_text)

# 3. Content-Based Filtering
tfidf_vectorizer = TfidfVectorizer()
tfidf_matrix = tfidf_vectorizer.fit_transform(articles_df['processed_content'])

def get_article_similarity(article_id, tfidf_matrix):
    article_index = articles_df[articles_df['article_id'] == article_id].index[0]
    similarity_scores = cosine_similarity(tfidf_matrix[article_index], tfidf_matrix)
    return similarity_scores

# 4. User Profile Creation
def create_user_profile(user_history_df, articles_df, tfidf_matrix):
    user_articles = user_history_df[user_history_df['user_id'] == 1]['article_id'].tolist()
    user_article_indices = [articles_df[articles_df['article_id'] == article_id].index[0] for article_id in user_articles]
    user_profile = tfidf_matrix[user_article_indices].mean(axis=0)
    return user_profile

user_profile = create_user_profile(user_history_df, articles_df, tfidf_matrix)

# 5. Contextual Boosting (Trending Topics)
def contextual_boost(article_content, trending_topics):
    boost_score = 0
    for topic in trending_topics:
        if topic.lower() in article_content.lower():
            boost_score += 0.1  # Adjust boost score as needed
    return boost_score

# 6. Recommendation Generation
def recommend_articles(user_profile, articles_df, tfidf_matrix, trending_topics):
    similarity_scores = cosine_similarity(user_profile, tfidf_matrix).flatten()
    
    # Apply contextual boosting
    for index, row in articles_df.iterrows():
        similarity_scores[index] += contextual_boost(row['content'], trending_topics)

    # Exclude articles the user has already read
    read_articles = user_history_df[user_history_df['user_id'] == 1]['article_id'].tolist()
    for article_id in read_articles:
        article_index = articles_df[articles_df['article_id'] == article_id].index[0]
        similarity_scores[article_index] = -1  # Ensure already read articles are not recommended

    recommended_indices = np.argsort(similarity_scores)[::-1]
    recommended_articles = articles_df.iloc[recommended_indices]
    return recommended_articles

recommended_articles = recommend_articles(user_profile, articles_df, tfidf_matrix, trending_topics)

# 7. Output (Top 2 Recommendations)
print("Recommended Articles for User 1:")
print(recommended_articles[['article_id', 'title']].head(2))