import sys
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_ollama.embeddings import OllamaEmbeddings
from langchain_ollama.chat_models import ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain


def main():
    # --- 1. Load Your Document ---
    # Load the PDF file from the local directory
    print("Loading your document...")
    loader = PyPDFLoader("operating_systems_three_easy_pieces.pdf")
    docs = loader.load()

    # --- 2. Split Document into Chunks ---
    # Large documents need to be split into smaller chunks for the model
    print("Splitting document into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)

    # --- 3. Set Up Local Embeddings (from Ollama) ---
    # This is the key: We use OllamaEmbeddings to create vectors locally.
    # We specify the 'nomic-embed-text' model we downloaded.
    print("Setting up local embeddings...")
    embeddings = OllamaEmbeddings(model="nomic-embed-text:v1.5")

    # --- 4. Create a Local Vector Store ---
    # We use FAISS to create a vector store from our document splits and local embeddings.
    # This entire database lives in your computer's RAM.
    print("Creating local vector store...")
    try:
        vectorstore = FAISS.from_documents(documents=splits, embedding=embeddings)
    except Exception as e:
        print(f"Error creating FAISS vector store: {e}")
        print(
            "This may be due to Ollama not running or the embedding model not being available."
        )
        print("Please ensure Ollama is running and you have pulled 'nomic-embed-text'.")
        sys.exit(1)

    # --- 5. Set Up the Local Chat Model (from Ollama) ---
    # We instantiate our local chat model, specifying the 'llama3:8b' model.
    print("Loading local chat model...")
    llm = ChatOllama(model="gemma3:1b")

    # --- 6. Create the RAG Chain ---

    # First, create a prompt template. This tells the LLM how to behave.
    # The 'context' and 'input' are variables we will fill in.
    prompt = ChatPromptTemplate.from_template(
        """
    You are an assistant for question-answering tasks. 
    Use the following pieces of retrieved context to answer the question. 
    If you don't know the answer, just say that you don't know. 
    Be concise.

    Context: {context}

    Question: {input}

    Answer:
    """
    )

    # This chain will take a question, format the prompt, and pass it to the LLM.
    question_answer_chain = create_stuff_documents_chain(llm, prompt)

    # This chain will take a user's question, fetch relevant documents
    # from the vector store (the 'retriever'), and then pass them
    # along with the question to the question_answer_chain.
    retriever = vectorstore.as_retriever()
    retrieval_chain = create_retrieval_chain(retriever, question_answer_chain)

    # --- 7. Ask a Question ---
    print("\n--- Your 100% Local RAG Chatbot is Ready! ---")
    print("Type 'exit' to quit.\n")

    while True:
        try:
            user_question = input("Ask a question about your document: ")
            if user_question.lower() == "exit":
                break

            if not user_question.strip():
                continue

            # Invoke the chain. This runs the entire RAG pipeline.
            response = retrieval_chain.invoke({"input": user_question})

            print("\nAnswer:")
            print(response["answer"])
            print("-" * 50)

        except EOFError:
            break
        except KeyboardInterrupt:
            break


if __name__ == "__main__":
    main()
