from langchain_openai import OpenAIEmbeddings

from dotenv import load_dotenv

from sklearn.metrics.pairwise import cosine_similarity

import numpy as np

load_dotenv()

embedding = OpenAIEmbeddings(
    model="text-embedding-3-small",
)

documents = [
    "virat kohli is a good batsman",
    "sachin tendulkar is god of cricket",
    "rohit sharma has 200 runs",
    "jasprit is a bowler"
]

query = 'tell me about virat kohli'

doc_embeddings = embedding.embed_documents(documents)

query_embedding = embedding.embed_query(query)
score = cosine_similarity([query_embedding],[doc_embeddings])[0]

index , score = sorted(list(enumerate(scores)),key = lambda x:x[1])[-1]
print(query)
print(documents[index])

print("similarity score is:",score)
