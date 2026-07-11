from langchain_text_splitters import CharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader


loader = PyPDFLoader(r'C:\Users\chira\langChain\TextSplitters\dl-curriculum.pdf')

docs = loader.load()

splitter = CharacterTextSplitter(
    chunk_size = 200,
    chunk_overlap = 0,
    separator='\n\n'
)

res = splitter.split_documents(docs)

print(res[0].page_content)