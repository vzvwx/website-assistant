# Website Assistant using RAG

# Mention the URL of any website
# Get answers for any questions related to that weblink

import streamlit as st

from rag import process_urls, generate_answer  # importing the functions from user defined rag module

st.title("Website Assistant using RAG")

url1 = st.sidebar.text_input("webpage-1 link")
url2 = st.sidebar.text_input("webpage-2 link")
url3 = st.sidebar.text_input("webpage-3 link")

process_url_button = st.sidebar.button("process urls")

placeholder = st.empty()  # reserve some space on the page to write content

# click button to start processing URLs
if process_url_button:
    urls = [url.strip() for url in (url1, url2, url3) if url != ""]  # storing URLs together in a list

    # process the urls
    # process_urls() function will process the data on the given URL
    for status in process_urls(urls):
        placeholder.text(status)

query = placeholder.text_input("Enter Query")

# 1. Based upon question, extract the data from chromadb
# 2. Send the data and question to LLM for processing
# 3. Show the final results

if query:
    answer = generate_answer(query)

    st.subheader("Answer")
    st.write(answer)
