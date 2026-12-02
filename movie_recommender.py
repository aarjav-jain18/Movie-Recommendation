import numpy as np
import pandas as pd


movies = pd.read_csv('tmdb_5000_movies.csv')
credits = pd.read_csv('tmdb_5000_credits.csv') 

print(movies.head(2))
print(movies.info())
print("Name of Columns present in dataset\n",movies.columns)

movies = movies.merge(credits, on='title')#combine two datasets on title column
print(movies.shape)

'''
Importtant columns we can use for recommendation system are:
1. genres   
2. keywords
3. title
4. Movie_id
5. Overview
6. cast
7. crew
and extra coloumn remove from dataset are:
'''

movies = movies[['movie_id','title','overview','genres','keywords','cast','crew']]#Use only important columns for recommendation system
print(movies.head(2))
print(movies.info())
print(movies.isnull().sum())
print(movies.dropna(inplace=True)) #remove null values
print(movies.isnull().sum())
print('Number of duplicate row present in coloumn:',movies.duplicated().sum())
print(movies.iloc[0].genres)

'''
convert all data in each coloumn into list form beacuse we can combine
gernes,keyword,cast,crew,overview coloum to each other for making the one coloumn

'''


import ast
def convert (obj):
    L=[]
    for i in ast.literal_eval(obj):
        L.append(i['name'])
    return L

movies['genres'] = movies['genres'].apply(convert)#convert genres in normal form 
print("Convert genres in name form remove id no:",movies.iloc[3].genres)

movies['keywords'] = movies['keywords'].apply(convert)#convert keywords in  normal form
print("Convert keywords in name form remove id no:",movies.iloc[3].keywords)


def convert3 (obj):
    L=[]
    counter = 0
    for i in ast.literal_eval(obj):
      if counter != 3:          # we use counter up to 3 beacause we can consider the main 3 character for movie recommendation and remove all side character and also remove the cast id,character name and etc we display only Cast main NAme
        L.append(i['name'])
        counter += 0
      else:
         break
     
    return L

movies ['cast'] = movies ['cast'].apply(convert3)
print(movies.head(2))
print(movies.iloc[0].cast)



print(movies['crew'][0])

def fetch_director (obj):
    L=[]
    for i in ast.literal_eval(obj):
      if i['job'] == 'Director':         # we use counter up to 3 beacause we can consider the main 3 character for movie recommendation and remove all side character and also remove the cast id,character name and etc we display only Cast main NAme
        L.append(i['name'])
        break
    return L

movies['crew'] = movies['crew'].apply(fetch_director)
print(movies.head(2))
print(movies.iloc[0].crew)


print(movies['overview'][0])
'''
overview coloumn contain data in string so we can convert this data into list
'''
movies['overview'] = movies['overview'].apply(lambda  x:x.split())
print(movies.iloc[0].overview)

"""we can remove blank between two words beacause we can train our model if starting words is of two different world so our
midel is confuse dse they recommend different movie in belaf of other movie 
so we can use manbda function to remove the blank space between the two space
syntax like this ---> movies['genres] = movies['genres].apply(lanbda x:[i.replace(" "," ") for i in x) """

movies['genres'] = movies['genres'].apply( lambda x:[i.replace(" ","") for i in x])
movies['keywords'] = movies['keywords'].apply(lambda x:[i.replace(" ","") for i in x])
movies['cast'] = movies['cast'].apply(lambda x:[i.replace(" ","") for i in x])
movies['crew'] = movies['crew'].apply(lambda x:[i.replace(" ","") for i in x])

print(movies.head(1))
print(movies.iloc[0].crew)

'''we can make new data frame for combine all coloums to each other
new dataset looking like: movie_id | title | [overview+genres+keywords+cast+crew]'''
movies['tags'] = movies['overview']+movies['genres']+movies['keywords']+movies['cast']+movies['crew']
print(movies.head(1))
#Remove other coloumns only 3 coloumns is present in our dataset:  movie_id | title |  tags 
new_df = movies[['movie_id','title','tags']]
print(new_df.head(1))


'''then in tags row data assemble in list form so be can convert data in text form'''
new_df['tags']=new_df['tags'].apply(lambda x:" ".join(x))
print(new_df.iloc[0].tags)
print(new_df.head(2))
print(new_df['tags'][2])


#Convert tags coloumn data convert into lower case beacuse they are recommended 
new_df['tags']=new_df['tags'].apply(lambda x:x.lower())
print(new_df.head(1))

'''Convert text in vector this process know as vectorization '''

from sklearn.feature_extraction.text import CountVectorizer
cv  = CountVectorizer( max_features = 5000 , stop_words='english')
vectors = cv.fit_transform(new_df['tags']).toarray()
# print(cv.fit_transform(new_df['tags']).toarray())#convert into matrics form
# print(cv.fit_transform(new_df['tags']).toarray().shape)
print(vectors)
print(vectors.shape)

'''we can use staming for read only one word like actor,actors 
[loving,loves,love]use staming so the read as [love,love,love]
staming is use to reduce similarr meaning words but almost same spelling only add s,ing,es etc at last
saming is belongs to nltk library so be can import nltk library'''
import nltk
from nltk.stem.porter import PorterStemmer
ps = PorterStemmer()

def stem (text):
    y=[]
    for i in text.split():
       y.append( ps.stem(i))
    
    return " ".join(y)

new_df['tags'] = new_df['tags'].apply(stem)
print(new_df.head(1))

'''find distance between two vectors so we can not use point to point distance we use the cosine distance means angle
between the two vectors angle(theeta) 
using the cosine distance we can use cosine_simillarity they belongs to sklearnkit library'''

from sklearn.metrics.pairwise import cosine_similarity
similarity=cosine_similarity(vectors)
print(similarity)
print(similarity.shape)

''' we can diaplay moviw in matrics form so we can sorted (assemble in ascending form)so the position of movie in matrics is
change is builds problem so we can use <"ENUMARATE"> function so they can convert list into tuple then we can sorted 
syntex like this --> sorted(list(enumerate(similarity[0])),reverse = true,key=lambda x:x=[1])'''

#movie_index = new_df[new_df['title']==movie].index[0] we can write movie name so  this line given the index of movie then
# index find the shortest distance movie and then they recommended

#using this syntax we can convert movie id to name print(new_df.iloc['movie_id'].title)
def recommend (movie):
    movie_index = new_df[new_df['title']==movie].index[0]
    distances = similarity[movie_index]
    movies_list=sorted(list(enumerate(distances)),reverse=True,key=lambda x:x[1])[1:6]
    
    for i in movies_list:
        print(new_df.iloc[i[0]].title)
    
recommend('Spider-Man 3')

# print(new_df.head(10))
import pickle 
pickle.dump(new_df,open('movie.pkl','wb'))
pickle.dump(similarity,open('similarity.pkl','wb'))
pickle.dump(new_df.to_dict(),open('movie_dict.pkl','wb'))