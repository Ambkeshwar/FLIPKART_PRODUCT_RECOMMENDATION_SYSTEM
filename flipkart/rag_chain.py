from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory

from flipkart.config import Config


class RAGChainBuilder:
    def __init__(self, vector_store):
        self.vector_store = vector_store
        self.model = ChatGroq(model=Config.RAG_MODEL, temperature=0.3)
        self.history_store = {}

    def _get_history(self, session_id: str) -> BaseChatMessageHistory:
        if session_id not in self.history_store:
            self.history_store[session_id] = ChatMessageHistory()
        return self.history_store[session_id]

    def build_chain(self):

        rewrite_prompt = ChatPromptTemplate.from_messages([
            ("system", "Rewrite the user's latest query as a standalone question."),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}")
        ])

        qa_prompt = ChatPromptTemplate.from_messages([
            ("system",
            """You are an e-commerce assistant.
            Use ONLY the context provided below.

            CONTEXT:
            {context}
            """),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}")
        ])

        rewrite_chain = (
                rewrite_prompt 
                | self.model 
                | RunnableLambda(lambda x: x.content)
            )


        def retrieve_docs(query: str):
            docs = self.vector_store.similarity_search(query, k=3)
            return "\n\n".join([d.page_content for d in docs])

        retriever_chain = RunnableLambda(
            lambda x: {
                "input": x["input"],
                "chat_history": x["chat_history"],
                "context": retrieve_docs(x["input"])
            }
        )

        answer_chain = (
            qa_prompt
            | self.model
            | RunnableLambda(lambda x: {"answer": x.content})
        )

        rag_chain = (
            {
                "input": lambda x: x["input"],
                "chat_history": lambda x: x.get("chat_history", []),
                "rewritten": rewrite_chain,
            }
            | RunnableLambda(lambda x: {
                "input": x["rewritten"],
                "chat_history": x["chat_history"]
            })
            | retriever_chain
            | answer_chain
        )

        return RunnableWithMessageHistory(
            rag_chain,
            self._get_history,
            input_messages_key="input",
            history_messages_key="chat_history",
            output_messages_key="answer"
        )

