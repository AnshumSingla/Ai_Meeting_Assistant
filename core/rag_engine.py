from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from core.vector_store import build_vector_store, load_vector_store, get_retriever
from core.llm import get_llm
from core.meeting_store import NOT_GENERATED

def format_docs(docs):
    return "\n\n".join([doc.page_content for doc in docs])

def build_rag_chain(transcript: str, summary: str = ""):

    if not transcript or not transcript.strip():
        raise ValueError("Cannot build meeting chat without a transcript.")

    vector_store = build_vector_store(transcript)

    retriever = get_retriever(vector_store, k=4)

    llm = get_llm()

    # The retrieved excerpts cover only a few passages, so the summary is
    # included to answer questions about the recording as a whole.
    if not summary or summary == NOT_GENERATED:
        summary = "No summary is available."

    prompt = ChatPromptTemplate.from_messages(

        [(
            "system",
            """You are an expert meeting assistant. Answer the user's question about
            the recording (a meeting or video) using ONLY the summary and transcript
            excerpts below.

            For questions about the recording as a whole, such as what it is about or
            its main points, describe it in your own words from the summary and
            excerpts, even if the transcript never states this directly.

            If the information is not in the summary or excerpts, say:
            "I could not find this information in the meeting transcript."

            Always be concise and precise. If quoting someone, mention it clearly.

            Summary of the whole recording:
            {summary}

            Transcript excerpts:
            {context}""",
        ),
        ("human", "{question}"),
    ]
    ).partial(summary=summary)

    rag_chain = (
        {"context": retriever | RunnableLambda(format_docs),
         "question": RunnablePassthrough()
         }
         | prompt | llm | StrOutputParser()
    )

    return rag_chain


def load_rag_chain():
    vector_store = load_vector_store()
    retriver = get_retriever(vector_store)

    llm = get_llm()
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """You are an expert meeting assistant. Answer the user's question
based ONLY on the meeting transcript context provided below.

If the answer is not found in the context, say:
"I could not find this information in the meeting transcript."

Always be concise and precise. If quoting someone, mention it clearly.

Context from meeting transcript:
{context}""",
        ),
        ("human", "{question}"),
    ])

    rag_chain = (
        {
            "context":  retriver| RunnableLambda(format_docs),
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain

def ask_question(rag_chain, question:str) -> str:
    print(f"Question : {question}")
    answer = rag_chain.invoke(question)
    print(f"answer :{answer}")
    return answer
