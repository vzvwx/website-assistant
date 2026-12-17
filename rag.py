# libraries
from uuid import uuid4  # to assign unique id to each chunk of data
from dotenv import load_dotenv  # to load the API key from .env
from pathlib import Path
from langchain_community.document_loaders import UnstructuredURLLoader  # to load the data
from langchain_core import embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter  # for chunking
from langchain_groq import ChatGroq
from langchain_chroma import Chroma
from langchain_huggingface.embeddings import HuggingFaceEmbeddings

# initialization (LLM, Vector DB)
load_dotenv()  # load the API key from the .env file

CHUNK_SIZE = 1000  # each chunk size will be 1000 characters
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # convert the text to vectors

# creating resources folder then vectorstore subfolder inside the CWD
VECTORSTORE_DIR = Path(__file__).parent/"resources"/"vectorstore"
COLLECTION_NAME = "web_assistant"
llm = None
vector_store = None

# initialize the LLM & Vector Database
def initialize_components():
    global llm, vector_store

    if llm is None:
        llm = ChatGroq(
                model = "openai/gpt-oss-120b",
                temperature = 0.7,
                max_tokens = 1000  # generate max 1000 tokens for each query
                )

    if vector_store is None:
        embeddings = HuggingFaceEmbeddings(
                model_name = EMBEDDING_MODEL,
                model_kwargs = {"trust_remote_code" : True}  # mark this library as trusted
                )

        # initialize the vector database
        vector_store = Chroma(
                collection_name = COLLECTION_NAME,  # collections are just like Tables in mysql
                embedding_function = embeddings,  # converting words to vectors
                persist_directory = "VECTORSTORE_DIR"  # the data persists across sessions
                )
        vector_store.reset_collection()

# helps us to process the data
# 1. retrieve the unstructured data from the website
# 2. chunk the data
# 3. embedding - convert to vector
# 4. store the embedding vector data in the chromadb

def process_urls(urls):
    # yield is similar to return statement in python
    # yield starts execution of a function from the same place where it left/return unlike "return" statement
    yield "initialize the components..."
    initialize_components()  # initializing LLM & Vector DB

    yield "Loading data from web URLs..."
    loader = UnstructuredURLLoader(urls = urls)  # created the object to load the data
    documents = loader.load()  # loaded data will be store in the documents

    yield "Chunking the data..."
    splitter = RecursiveCharacterTextSplitter(
            # \n\n - paragraph, \n - new line, "." - end of sentence, " " - word
            separators = ["\n\n", "\n", ".", " "],  # make the chunking meaning
            chunk_size = CHUNK_SIZE,  # passing the chunk size
            chunk_overlap = 100  # 100 characters will be common between
            )

    docs = splitter.split_documents(documents)

    # storing the data into the chromadb
    # created a unique ID for every chunk using list comprehension
    # number of unique id = number of chunks in docs
    ids = [str(uuid4()) for i in range(len(docs))]
    vector_store.add_documents(docs, ids = ids)

    yield "Data Stored successfully in ChromaDB"

# 1. retrieve data from chromadb database for query
# 2. send query + chromadb data to LLM
# 3. reply the final results
def generate_answer(query):
    if not vector_store:  # checking if the vector database is empty
        raise RuntimeError("Vector database is Empty")  # raise error if empty

    # retrieve the data from the vector database
    retriever = vector_store.as_retriever()  # created an object for retrieving the data
    docs = retriever.invoke(query)  # invoking/retrieving data based upon the query

    # combine all the chunks together
    # .join() helps to join multiple strings
    # "\n\n" - double new line - paragraph - every chunk will be joined after 2 new lines
    # doc.page_content - doc can contain lots of information. page_content will only retrieve text
    # combining every sub-document(chunk) together
    total_content = "\n\n".join([doc.page_content for doc in docs])

    # combine the data and query in an LLM prompt
    prompt = f"""
              You are a helpful document analyzer and assistant.
              Answer the query in One line.
              I am sharing below query as well as document.
              Do not hallucinate, just give the answer from the shared document.
              If you do not have an answer then simply reply "I don't know"

              Query: {query}

              Document: {total_content}
    """
    response = llm.invoke(prompt)
    return response.content.strip()
