from langchain_community.chat_models import ChatTongyi
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.tools import retriever
from vector_stores import VectorStoreService
from langchain_community.embeddings import DashScopeEmbeddings
import config_data as conf
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.chat_models.tongyi import ChatTongyi
from langchain_core.documents import Document
class RagService:
    def __init__(self):
        self.vector_store = VectorStoreService(
            embedding=DashScopeEmbeddings(model=conf.embedding_model_name)
        )
        self.prompt_template = ChatPromptTemplate.from_messages(
            [
                ("system", "以我提供的已知参考资料为主，"
                 "简洁和专业的回答用户问题。参考资料:{context}。"),
                ("user", "请回答用户提问: {input}")
            ]
        )
        self.chat_model = ChatTongyi(model=conf.chat_model_name)
        self.chain = self.__get_chain()
    def  __get_chain(self):
        """获取最终的执行链"""
        retriever = self.vector_store.get_retriever()
        def format_document(docs:list[Document]):
            if not docs:
                return "无相关参考资料"
            formatted_str = ""
            for doc in docs:
                formatted_str += f"文档片段:{doc.page_content}\n文档元数据:{doc.metadata}\n"
            return formatted_str
        chain = (
            {
                "input":RunnablePassthrough(),
                "context":retriever | format_document
            } | self.prompt_template | self.chat_model | StrOutputParser()
        )
        return chain

if __name__ == "__main__":
    res = RagService().chain.invoke("我体重180斤,尺码推荐")
    print(res)

