# import os
# import time
# import pickle
# import streamlit as st
# from dotenv import load_dotenv

# from langchain_openai import ChatOpenAI, OpenAIEmbeddings
# from langchain.chains import RetrievalQAWithSourcesChain
# from langchain.text_splitter import RecursiveCharacterTextSplitter
# from langchain_community.document_loaders import UnstructuredURLLoader
# from langchain_community.vectorstores import FAISS

# # -----------------------------
# # Load Environment Variables
# # -----------------------------
# load_dotenv()

# if not os.getenv("OPENAI_API_KEY"):
#     st.error("OPENAI_API_KEY not found in .env file")
#     st.stop()

# # -----------------------------
# # Streamlit UI
# # -----------------------------
# st.set_page_config(page_title="News Research Tool", page_icon="📈", layout="wide")

# st.title("News Research Tool 📈")
# st.sidebar.title("News Article URLs")

# # -----------------------------
# # URL Inputs
# # -----------------------------
# urls = []
# for i in range(3):
#     url = st.sidebar.text_input(f"URL {i+1}")
#     if url.strip():
#         urls.append(url.strip())

# process_url_clicked = st.sidebar.button("Process URLs")

# # -----------------------------
# # Constants
# # -----------------------------
# file_path = "faiss_store_openai.pkl"
# main_placeholder = st.empty()

# # -----------------------------
# # LLM
# # -----------------------------
# llm = ChatOpenAI(
#     model="gpt-4o-mini",
#     temperature=0.7,
#     max_tokens=500
# )

# # -----------------------------
# # Process URLs
# # -----------------------------
# if process_url_clicked:

#     if not urls:
#         st.warning("Please enter at least one valid URL.")
#         st.stop()

#     try:
#         # Load URLs
#         main_placeholder.text("Loading data... ✅")
#         loader = UnstructuredURLLoader(urls=urls)
#         data = loader.load()

#         if not data:
#             st.error("No content loaded from URLs.")
#             st.stop()

#         # Split text
#         main_placeholder.text("Splitting text... ✅")

#         text_splitter = RecursiveCharacterTextSplitter(
#             separators=["\n\n", "\n", ".", ","],
#             chunk_size=1000,
#             chunk_overlap=200
#         )

#         docs = text_splitter.split_documents(data)

#         # Embeddings
#         main_placeholder.text("Creating embeddings... ✅")

#         embeddings = OpenAIEmbeddings()

#         vectorstore = FAISS.from_documents(docs, embeddings)

#         # Serialize and save
#         serialized_data = vectorstore.serialize_to_bytes()

#         with open(file_path, "wb") as f:
#             pickle.dump(serialized_data, f)

#         time.sleep(1)

#         main_placeholder.success("URLs processed successfully ✅")

#     except Exception as e:
#         st.error(f"Error while processing URLs: {str(e)}")

# # -----------------------------
# # Question Input
# # -----------------------------
# query = st.text_input("Question:")

# # -----------------------------
# # Query Handling
# # -----------------------------
# if query:

#     if not os.path.exists(file_path):
#         st.warning("Please process URLs first.")
#         st.stop()

#     try:
#         with open(file_path, "rb") as f:
#             serialized_data = pickle.load(f)

#         embeddings = OpenAIEmbeddings()

#         vectorstore = FAISS.deserialize_from_bytes(
#             embeddings=embeddings,
#             serialized=serialized_data,
#             allow_dangerous_deserialization=True
#         )

#         chain = RetrievalQAWithSourcesChain.from_chain_type(
#             llm=llm,
#             retriever=vectorstore.as_retriever(search_kwargs={"k": 4})
#         )

#         result = chain.invoke({"question": query})

#         st.header("Answer")
#         st.write(result["answer"])

#         sources = result.get("sources", "")

#         if sources:
#             st.subheader("Sources")
#             for source in sources.split("\n"):
#                 if source.strip():
#                     st.write(source)

#     except Exception as e:
#         st.error(f"Error while answering query: {str(e)}")








import os
import time
import pickle
import streamlit as st
from dotenv import load_dotenv

# Compatible with your installed stack:
# langchain==0.3.27
# langchain-openai==0.2.14
# langchain-community==0.3.27

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.chains import RetrievalQAWithSourcesChain
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_community.vectorstores import FAISS


# --------------------------------------------------
# Load .env
# --------------------------------------------------
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    st.error("OPENAI_API_KEY not found in .env file")
    st.stop()


# --------------------------------------------------
# Streamlit Config
# --------------------------------------------------
st.set_page_config(
    page_title="News Research Tool",
    page_icon="📈",
    layout="wide"
)

st.title("News Research Tool 📈")
st.sidebar.title("News Article URLs")


# --------------------------------------------------
# Sidebar URL Inputs
# --------------------------------------------------
urls = []

for i in range(3):
    url = st.sidebar.text_input(f"URL {i+1}", key=f"url_{i}")
    if url.strip():
        urls.append(url.strip())


process_url_clicked = st.sidebar.button("Process URLs")


# --------------------------------------------------
# File Storage
# --------------------------------------------------
file_path = "faiss_store_openai.pkl"


# --------------------------------------------------
# Main Placeholder
# --------------------------------------------------
main_placeholder = st.empty()


# --------------------------------------------------
# LLM
# --------------------------------------------------
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.7,
    max_tokens=500
)


# --------------------------------------------------
# Process URLs
# --------------------------------------------------
if process_url_clicked:

    if len(urls) == 0:
        st.warning("Please enter at least one URL.")
        st.stop()

    try:
        # Step 1: Load Data
        main_placeholder.text("Loading URLs... ✅")

        loader = UnstructuredURLLoader(urls=urls)
        data = loader.load()

        if len(data) == 0:
            st.error("No content found in given URLs.")
            st.stop()

        # Step 2: Split Documents
        main_placeholder.text("Splitting text... ✅")

        splitter = RecursiveCharacterTextSplitter(
            separators=["\n\n", "\n", ".", ","],
            chunk_size=1000,
            chunk_overlap=200
        )

        docs = splitter.split_documents(data)

        # Step 3: Embeddings
        main_placeholder.text("Creating embeddings... ✅")

        embeddings = OpenAIEmbeddings()

        # Step 4: Vector Store
        vectorstore = FAISS.from_documents(docs, embeddings)

        # Step 5: Save
        serialized_data = vectorstore.serialize_to_bytes()

        with open(file_path, "wb") as f:
            pickle.dump(serialized_data, f)

        time.sleep(1)

        main_placeholder.success("URLs processed successfully ✅")

    except Exception as e:
        st.error(f"Processing Error: {str(e)}")


# --------------------------------------------------
# Question Input
# --------------------------------------------------
query = st.text_input("Question:")


# --------------------------------------------------
# Answer Query
# --------------------------------------------------
if query:

    if not os.path.exists(file_path):
        st.warning("Please process URLs first.")
        st.stop()

    try:
        # Load saved vector DB
        with open(file_path, "rb") as f:
            serialized_data = pickle.load(f)

        embeddings = OpenAIEmbeddings()

        vectorstore = FAISS.deserialize_from_bytes(
            embeddings=embeddings,
            serialized=serialized_data,
            allow_dangerous_deserialization=True
        )

        # Retriever
        retriever = vectorstore.as_retriever(
            search_kwargs={"k": 4}
        )

        # Chain
        chain = RetrievalQAWithSourcesChain.from_chain_type(
            llm=llm,
            retriever=retriever,
            chain_type="stuff"
        )

        # Ask
        result = chain.invoke(
            {"question": query},
            return_only_outputs=True
        )

        # Output
        st.header("Answer")
        st.write(result["answer"])

        # Sources
        sources = result.get("sources", "")

        if sources.strip():
            st.subheader("Sources")

            for source in sources.split("\n"):
                if source.strip():
                    st.write(source)

    except Exception as e:
        st.error(f"Query Error: {str(e)}")