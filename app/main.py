from flask import Flask, render_template, request
import pickle
from sklearn.metrics.pairwise import cosine_similarity

# Load models and data
tfidf = pickle.load(open('app/models/tfidf_vectorizer.pkl', 'rb'))
similarity_matrix = pickle.load(open('app/models/similarity_matrix.pkl', 'rb'))
df = pickle.load(open('app/models/anime_data.pkl', 'rb'))

app = Flask(__name__)

def recommend(title, n=5):
    if title not in df['title'].values:
        return None
    idx = df[df['title'] == title].index[0]
    sim_scores = list(enumerate(similarity_matrix[idx].toarray().flatten()))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    top_indices = [i[0] for i in sim_scores[1:n+1]]
    return df.iloc[top_indices][['title', 'genres', 'score']].values.tolist()

@app.route('/')
def home():
    anime_list = df['title'].tolist()
    return render_template('index.html', anime_list=anime_list)

@app.route('/recommend', methods=['POST'])
def recommend_page():
    title = request.form['anime_name']
    results = recommend(title)
    if results is None:
        return render_template('results.html', title=title, not_found=True)
    return render_template('results.html', title=title, results=results)

if __name__ == '__main__':
    app.run(debug=True)
