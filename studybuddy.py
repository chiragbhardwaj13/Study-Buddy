import streamlit as st
import tempfile
import os
from dotenv import load_dotenv
from langchain.prompts import PromptTemplate
# from langchain.chains import LLMChain, RetrievalQA
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai.embeddings import GoogleGenerativeAIEmbeddings
from langchain_google_genai import GoogleGenerativeAI

if "GOOGLE_API_KEY" in st.secrets:
    os.environ["GOOGLE_API_KEY"] = st.secrets["GOOGLE_API_KEY"]
else:
    from dotenv import load_dotenv
    load_dotenv()

# ------------------ LLM Model ------------------
llm=GoogleGenerativeAI(model="gemini-2.0-flash")
parser=StrOutputParser()

# ------------------ Streamlit UI ------------------
st.set_page_config(page_title="📚 StudyBuddy: GenAI App")
st.sidebar.header("📘 Choose Action")
app_mode=st.sidebar.radio("Select Mode", ["Explain Concept", "Ask from File (RAG)"])

# ------------------ Explain using llm model ------------------

if app_mode== "Explain Concept":
    st.title("📚 StudyBuddy - Your AI-Powered Study Assistant")

    st.subheader("🧠 Concept Explainer")

    concept=st.text_input("Enter a topic you want explained:")
    level=st.selectbox("Choose difficulty level:", ["5th grader", "high schooler", "college student","software engineer"])

    if st.button("Explain"):
        template=PromptTemplate(
            input_variables=["concept", "level"],
            template="Explain the concept of {concept} to a {level} level student in a simple and friendly way."
        )
        chain=template | llm | parser
        result=chain.invoke({'concept': concept, 'level': level})
        st.markdown("**Explanation:**")
        st.write(result)

# ------------------ RAG Implementation ------------------
else:
    st.title("📚 StudyBuddy: Understand Your Notes Better with AI")

    # --- Upload file & Query Input ---
    uploaded_file=st.file_uploader("Upload a PDF or TXT file", type=["pdf", "txt"])
    query=st.text_input("Ask a question about your uploaded document:")

    # --- Load File ---
    def load_document(file):
        if file.name.endswith(".pdf"):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(file.read())
                loader =PyPDFLoader(tmp_file.name)
        elif file.name.endswith(".txt"):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as tmp_file:
                tmp_file.write(file.read())
                loader =TextLoader(tmp_file.name)
        else:
            return []
        return loader.load()

    # --- RAG Logic ---
    if uploaded_file:
        st.success("✅ File uploaded successfully!")

        # 1. Load documents
        docs=load_document(uploaded_file)

        # 2. Chunking
        splitter=RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks=splitter.split_documents(docs)

        # 3. Embedding & Vectorstore
        embeddings=GoogleGenerativeAIEmbeddings(model="models/embedding-001")
        vectorstore=FAISS.from_documents(chunks, embedding=embeddings)
        retriever=vectorstore.as_retriever(search_kwargs={"k": 3})

        # 4. Prompt Template
        prompt_template = PromptTemplate(
            input_variables=["context", "question"],
            template="""
                You are a helpful AI assistant.
                Use the context provided below to answer the question in a detailed, easy-to-understand, and student-friendly way with addition information.Context:{context}Question:{question} Helpful Answer:
            """
        )

        # 5. QA Chain using Gemini and Prompt
        def generate_answer(context_docs, user_question):
            context= "\n\n".join([doc.page_content for doc in context_docs])
            prompt=prompt_template.format(context=context,question=user_question)
            return llm.invoke(prompt)
    
        # 6. Ask Question
        if query:
            matched_docs=retriever.get_relevant_documents(query)
            response=generate_answer(matched_docs, query)

            st.markdown("### 📘 Answer")
            st.write(response)

            st.markdown("---")
            st.markdown("### 🔍 Source Chunks Used")
            for i, doc in enumerate(matched_docs):
                st.markdown(f"**Chunk {i+1}:**")
                st.write(doc.page_content)
