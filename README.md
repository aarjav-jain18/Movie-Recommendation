# Movie-Recommendation
Built a Movie Recommendation System using Python, Machine Learning, the TMDB 5000 Movies Dataset, and the TMDB API. The project filters and preprocesses movie data, applies vectorization to find similar movies, and displays personalized recommendations with posters through a Streamlit web application.

This project is an AI-powered Movie Recommendation System developed using **Python**, **Machine Learning**, and the **TMDB 5000 Movies Dataset**. It helps users discover movies based on content similarity instead of popularity or ratings. By analyzing features such as genres, keywords, cast, crew, and movie overviews, the system recommends films with similar themes and characteristics.

The recommendation engine follows a **content-based filtering** approach. After cleaning and preprocessing the dataset, important movie features are combined into a single text representation. The text is converted into numerical vectors using **CountVectorizer**, and **Cosine Similarity** is used to measure the similarity between movies. A precomputed similarity matrix is stored using **Pickle**, allowing the application to generate recommendations quickly and efficiently.

The project also integrates the **TMDB API** to fetch live movie posters and additional metadata, making the recommendations more informative and visually appealing. A user-friendly interface built with **Streamlit** enables users to search for a movie and instantly receive a list of similar recommendations.

This project demonstrates the practical use of **Natural Language Processing (NLP)**, **feature engineering**, **machine learning**, **data preprocessing**, and **REST API integration** in solving a real-world recommendation problem. It highlights how textual movie information can be transformed into meaningful vectors to build an intelligent recommendation engine.

Designed with a modular architecture, the system can be extended with features such as hybrid recommendation techniques, personalized user profiles, watchlists, sentiment analysis, advanced search filters, trailer integration, and cloud deployment. These enhancements can further improve recommendation quality and user experience.

Overall, this project showcases an end-to-end machine learning workflow, from data preparation and model development to API integration and web application deployment. It demonstrates strong practical skills in **Python**, **Pandas**, **NumPy**, **Scikit-learn**, **Streamlit**, and API-based application development, making it an excellent portfolio project for learning recommendation systems and modern machine learning applications.

