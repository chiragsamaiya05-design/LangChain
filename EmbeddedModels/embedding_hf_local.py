from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2") 

text = "Deep learning is a subset of machine learning that focuses on neural networks with many layers. It has revolutionized the field of artificial intelligence by enabling the development of models that can learn from large amounts of data and perform complex tasks such as image recognition, natural language processing, and speech recognition.    Deep learning models are inspired by the structure and function of the human brain, and they consist of interconnected layers of artificial neurons that process and transform data. These models can automatically learn features from raw data, eliminating the need for manual feature engineering.    The success of deep learning can be attributed to several factors, including the availability of large datasets,"

vector = embeddings.embed_query(text)
print(str(vector))