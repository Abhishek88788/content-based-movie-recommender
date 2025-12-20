<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine_Learning-00C853?style=for-the-badge&logo=tensorflow&logoColor=white)
![NLP](https://img.shields.io/badge/NLP-FF6F00?style=for-the-badge&logo=openai&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Hugging Face](https://img.shields.io/badge/🤗_Hugging_Face-FFD21E?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Live-00C853?style=for-the-badge)

# 🎬 Content-Based Movie Recommendation System

### *Netflix-style movie recommendations using NLP & Cosine Similarity*

> **"This system understands movie content and recommends what to watch next — not based on ratings, but on meaning."**

<br>

[![Live Demo](https://img.shields.io/badge/🚀_LIVE_DEMO-E50914?style=for-the-badge&logoColor=white)](https://huggingface.co/spaces/abhishek88788/movie-recommender-nlp)
[![GitHub](https://img.shields.io/badge/⭐_STAR_REPO-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/Abhishek88788/content-based-movie-recommender)

</div>

---

## 📖 Table of Contents

- [🌟 Project Overview](#-project-overview)
- [🧠 How It Works](#-how-it-works)
- [📊 Visual Analysis](#-visual-analysis)
- [🛠 Tech Stack](#-tech-stack)
- [📁 Project Structure](#-project-structure)
- [⚙️ Installation & Setup](#️-installation--setup)
- [🔐 API Configuration](#-api-configuration)
- [👨‍💻 Developer](#-developer)
- [⭐ Support](#-support)

---

## 🌟 Project Overview

This is a **Content-Based Movie Recommendation System** inspired by platforms like **Netflix**.

Unlike collaborative filtering (which uses user ratings), this system recommends movies based on **content similarity** by analyzing:

<div align="center">

| 📝 Overview | 🎭 Genres | 🔖 Keywords | 🎬 Cast | 🎥 Director |
|:---:|:---:|:---:|:---:|:---:|
| Plot synopsis | Movie categories | Thematic tags | Lead actors | Film director |

</div>

### 🎯 Goal
Recommend movies that *feel similar* in content and theme, regardless of popularity or ratings.

---

## 🧠 How It Works

At the core lies **Natural Language Processing (NLP)** and **Cosine Similarity**.

```mermaid
graph LR
    A[Movie Data] --> B[Text Preprocessing]
    B --> C[Tokenization & Stemming]
    C --> D[Bag of Words Vectorization]
    D --> E[Cosine Similarity Matrix]
    E --> F[Top 5 Recommendations]
    
    style A fill:#FF6F00,stroke:#333,stroke-width:2px
    style F fill:#00C853,stroke:#333,stroke-width:2px
```

### 🔹 Step-by-Step Pipeline

1. **Feature Engineering**: Merge multiple text fields (overview, genres, keywords, cast, crew) into a single `tags` feature
2. **Text Preprocessing**: Clean and normalize text (lowercase, tokenization, stemming with Porter Stemmer)
3. **Vectorization**: Convert text into numerical vectors using **Bag of Words**
4. **Similarity Computation**: Calculate **Cosine Similarity** between all movie vectors
5. **Recommendation**: Return **Top 5** most similar movies

### 📐 The Math Behind It

```python
from sklearn.metrics.pairwise import cosine_similarity

# Cosine Similarity Formula:
# similarity(A, B) = (A · B) / (||A|| × ||B||)
```

**🎯 Smaller cosine angle → Higher similarity**

> Movies with similar content will have cosine similarity values closer to 1.

---

## 📊 Visual Analysis

> These visualizations are generated in the Jupyter Notebook (`notebooks/movie_recommender_analysis.ipynb`)

<div align="center">

### 🔹 Top 5 Similar Movies Example
*Shows how recommendations are selected for a given movie*

![Top Similar Movies](assets/top_similar_movies_bar.png)

---

### 🔹 Cosine Similarity Heatmap
*Visual representation of similarity between movies*

![Similarity Heatmap](assets/cosine_similarity_heatmap.png)

---

### 🔹 Distribution of Similarity Scores
*Most movies are weakly similar; only a few are strongly related*

![Similarity Distribution](assets/similarity_distribution.png)

</div>

---

## 🛠 Tech Stack

<div align="center">

| Category | Technologies |
|:---:|:---|
| **Language** | ![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) |
| **Data Processing** | ![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white) |
| **Machine Learning** | ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white) |
| **NLP** | Tokenization, Stemming (Porter Stemmer), Bag-of-Words |
| **Algorithm** | Cosine Similarity |
| **Web Framework** | ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white) |
| **API** | TMDB API (Movie posters & metadata) |
| **Deployment** | ![Hugging Face](https://img.shields.io/badge/Hugging_Face-FFD21E?style=flat-square&logo=huggingface&logoColor=black) |

</div>

---

## 📁 Project Structure

```
content-based-movie-recommender/
│
├── 📄 app.py                          # Main Streamlit application
├── 📄 requirements.txt                # Python dependencies
├── 📄 README.md                       # Project documentation
│
├── 📂 assets/                         # Visual analysis images
│   ├── top_similar_movies_bar.png
│   ├── cosine_similarity_heatmap.png
│   └── similarity_distribution.png
│
├── 📂 notebooks/                      # Jupyter notebooks
│   └── movie_recommender_analysis.ipynb
│
└── 📂 .streamlit/                     # Streamlit configuration
    └── secrets.toml                   # API keys (not in repo)
```

### ⚠️ Important: `.pkl` Files

The following files are **not included** in the repository due to GitHub size limits:
- `movies.pkl` - Processed movie data
- `similarity.pkl` - Precomputed cosine similarity matrix

**You must generate them locally** using the Jupyter Notebook (see [Installation](#️-installation--setup)).

---

## ⚙️ Installation & Setup

### 🔹 Prerequisites

- Python 3.10 or higher
- pip package manager
- TMDB API key ([Get one here](https://www.themoviedb.org/settings/api))

### 🔹 Step 1: Clone the Repository

```bash
git clone https://github.com/Abhishek88788/content-based-movie-recommender.git
cd content-based-movie-recommender
```

### 🔹 Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

### 🔹 Step 3: Generate `.pkl` Files

Open and run all cells in the Jupyter Notebook:

```bash
jupyter notebook notebooks/movie_recommender_analysis.ipynb
```

This will:
- ✅ Process the dataset
- ✅ Build the similarity matrix
- ✅ Generate `movies.pkl` and `similarity.pkl`

### 🔹 Step 4: Configure TMDB API Key

Create `.streamlit/secrets.toml`:

```toml
TMDB_API_KEY = "your_api_key_here"
```

### 🔹 Step 5: Run the Application

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`

---

## 🔐 API Configuration

### Get Your TMDB API Key

1. Create a free account at [TMDB](https://www.themoviedb.org/signup)
2. Navigate to **Settings → API → Request API Key**
3. Follow the instructions to get your key

### Configure Locally

Create `.streamlit/secrets.toml`:

```toml
TMDB_API_KEY = "your_api_key_here"
```

### For Hugging Face Deployment

Add the key in **Space Settings → Repository secrets**

---

## 🎯 How to Use

1. **Select a Movie** - Choose from the dropdown menu
2. **Get Recommendations** - Click "Show Recommendations"
3. **View Results** - See 5 similar movies with posters
4. **Explore More** - Select any recommended movie to discover more

---

## 👨‍💻 Developer

<div align="center">

### **Abhishek Nishad**
*Machine Learning Engineer | Data Science Enthusiast*

Building real-world ML systems that make an impact

<br>

[![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/Abhishek88788)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/abhishek-nishad-dev/)
[![Discord](https://img.shields.io/badge/Discord-5865F2?style=for-the-badge&logo=discord&logoColor=white)](https://discord.com/users/abhishek88788)

</div>

---

## ⭐ Support

<div align="center">

### If you find this project useful:

[![Star Repository](https://img.shields.io/badge/⭐_STAR_THIS_REPO-FFD700?style=for-the-badge)](https://github.com/Abhishek88788/content-based-movie-recommender)
[![Try Live Demo](https://img.shields.io/badge/🚀_TRY_LIVE_DEMO-E50914?style=for-the-badge)](https://huggingface.co/spaces/abhishek88788/movie-recommender-nlp)
[![Report Issues](https://img.shields.io/badge/🐛_REPORT_ISSUES-181717?style=for-the-badge&logo=github)](https://github.com/Abhishek88788/content-based-movie-recommender/issues)

<br>

**Share with movie enthusiasts 🍿 | Connect for collaboration 🤝**

</div>

---

## 📄 License

This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- **[The Movie Database (TMDB)](https://www.themoviedb.org/)** - Movie data and API
- **[Hugging Face](https://huggingface.co/)** - Deployment platform
- **[Streamlit](https://streamlit.io/)** - Web framework
- **Kaggle Community** - For the dataset

---

<div align="center">

**Made with ❤️ by [Abhishek Nishad](https://github.com/Abhishek88788)**

[🚀 Try the App](https://huggingface.co/spaces/abhishek88788/movie-recommender-nlp) • [📖 Documentation](https://github.com/Abhishek88788/content-based-movie-recommender) • [⭐ Star on GitHub](https://github.com/Abhishek88788/content-based-movie-recommender)

![Visitors](https://visitor-badge.laobi.icu/badge?page_id=Abhishek88788.content-based-movie-recommender)
![GitHub Stars](https://img.shields.io/github/stars/Abhishek88788/content-based-movie-recommender?style=social)
![GitHub Forks](https://img.shields.io/github/forks/Abhishek88788/content-based-movie-recommender?style=social)

</div>
