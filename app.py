import streamlit as st
import fitz
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# .env 파일에서 환경 변수(OpenAI API Key 등) 로드
load_dotenv()

# Streamlit 페이지 설정
st.set_page_config(page_title="PDF Q&A 챗봇", page_icon="📄", layout="centered")
st.title("📄 보험 약관 Q&A 시스템")
st.markdown("업로드한 PDF 문서를 바탕으로 AI가 질문에 답변해 드립니다.")

# 데이터 처리 및 벡터스토어 생성 함수 (캐싱 적용으로 속도 최적화)
@st.cache_resource
def data_processing(uploaded_file):
    # 업로드된 파일 스트림 읽기
    pdf_bytes = uploaded_file.read()
    pdf_doc = fitz.open(stream=pdf_bytes, filetype="pdf")

    text = ""
    for page in pdf_doc:
        text += page.get_text()
        text += '\n\n'

    # 텍스트 청크 분할
    text_splitters = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = text_splitters.split_text(text)

    # 벡터스토어 생성
    vectorstore = FAISS.from_texts(
        chunks, 
        OpenAIEmbeddings(model="text-embedding-3-large")
    )
    return vectorstore

# 1. 파일 업로드 UI
uploaded_file = st.file_uploader("PDF 파일을 업로드하세요.", type=["pdf"])

if uploaded_file is not None:
    # 벡터스토어 생성 (이미 생성된 경우 캐시된 데이터 사용)
    with st.spinner("PDF 문서를 분석하는 중입니다... 잠시만 기다려주세요."):
        vectorstore = data_processing(uploaded_file)
    st.success("문서 분석 완료!")

    # 2. 사용자 질문 입력 UI
    query = st.text_input(
        "질문을 입력하세요:", 
        placeholder="예: 매달 납입해야하는 보험료 알려줘.",
        key="user_query"
    )

    # 질문이 입력되었을 때 실행
    if query:
        with st.spinner("답변을 생성하고 있습니다..."):
            # 유사도 검색
            docs = vectorstore.similarity_search_with_score(query, k=10)

            # 컨텍스트 구성
            context = ""
            for i in docs:
                context += i[0].page_content
                context += "\n\n"

            # LLM 및 체인 설정
            # (주어진 코드의 'gpt-5.5' 모델명을 유지했습니다. 필요시 'gpt-4o' 등으로 변경하여 사용하세요.)
            llm = ChatOpenAI(temperature=0, model='gpt-5.5')

            prompt_text = """다음 배경 지식을 사용해서 질문에 대답해 주세요.

배경지식
{context}
============
질문
{question}"""

            prompt = ChatPromptTemplate.from_template(prompt_text)
            chain = prompt | llm | StrOutputParser()

            # 체인 실행
            inputs = {"context": context, 'question': query}
            response = chain.invoke(inputs)

            # 3. 결과 출력 UI
            st.markdown("---")
            st.subheader("🤖 AI 답변")
            st.write(response)
