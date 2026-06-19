import streamlit as st
import fitz  # PyMuPDF
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from dotenv import load_dotenv
import os

load_dotenv()

st.set_page_config(page_title="보험 약관 Q&A 챗봇", page_icon="📄")
st.title("📄 보험 약관 Q&A 서비스")
st.caption("PDF 내용을 기반으로 궁금한 점을 답변해 드립니다.")

# 1. PDF 로드 및 벡터스토어 생성 함수 (개선 버전)
@st.cache_resource
def init_vectorstore(pdf_path):
    with st.spinner("PDF 문서의 레이아웃과 표 구조를 분석하며 정밀하게 읽어오는 중..."):
        pdf_doc = fitz.open(pdf_path)
        text = ""
        for page in pdf_doc:
            # [개선 1] sort=True 옵션으로 텍스트와 표 레이아웃이 꼬이지 않게 순서대로 추출합니다.
            page_text = page.get_text("text", sort=True)
            text += page_text + '\n\n'

        # [개선 2] 보험 약관의 긴 문장과 표 조건을 담을 수 있도록 청크 크기를 늘립니다.
        text_splitters = RecursiveCharacterTextSplitter(
            chunk_size=1200, 
            chunk_overlap=250,
            separators=["\n\n", "\n", " ", ""]
        )
        chunks = text_splitters.split_text(text)

        # 벡터스토어 생성
        embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
        vectorstore = FAISS.from_texts(chunks, embeddings)

        # [개선 3] 검색 시 관련 문서 조각을 기존 4개에서 6개(k=6)로 늘려 정보 유실을 방지합니다.
        return vectorstore.as_retriever(search_kwargs={"k": 6})

# PDF 파일 경로 지정 (코드와 같은 폴더에 있어야 합니다)
PDF_FILE_PATH = "9회주는 암보험Plus_해약환급금 미지급형.pdf"

try:
    # 리트리버 초기화
    retriever = init_vectorstore(PDF_FILE_PATH)
    st.success("✅ 문서 분석 완료! 이제 질문을 입력하실 수 있습니다.")

    # 2. RAG 체인 구성 (프롬프트 대폭 강화)
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0) # 정확성을 위해 temperature는 0 고정

    template = """당신은 보험 약관을 완벽하게 분석하는 전문 AI 상담사입니다.
주어진 약관 내용을 바탕으로 사용자의 질문에 친절하고 명확하게 답변해 주세요.

[답변 지침]
1. 숫자가 포함된 정보(보험료, 가입금액, 나이, 납입기간 등)는 문서에 적힌 그대로 정확하게 전달하세요.
2. 약관 내에 표(Table) 형태로 존재하는 정보라면, 가독성을 위해 마크다운 표나 불릿 포인트(* 등)로 정리해서 보여주세요.
3. 문서 내용만으로 특정 개인의 정확한 보험료를 알 수 없다면(보통 나이별/성별 예시표만 존재함), 예시표에 나와 있는 기준과 금액을 토대로 안내해 주세요.
4. 문서에 없는 내용을 절대로 상상하거나 지어내서 답변하지 마세요. 약관에서 찾을 수 없다면 "제시된 약관 내용에서는 해당 정보를 찾을 수 없습니다."라고 명확히 답변하세요.

# 약관 내용:
{context}

# 사용자 질문:
{question}

# AI 상담사 답변:"""

    prompt = ChatPromptTemplate.from_template(template)

    # 체인 연결
    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    # 3. 사용자 UI 및 질문 입력
    st.markdown("---")
    user_question = st.text_input(
        "💡 궁금한 점을 입력하세요:", 
        placeholder="예시: 40세 남성 기준 월 보험료 예시가 어떻게 되나요?"
    )

    if user_question:
        with st.spinner("약관을 정밀 탐색하여 답변을 생성하는 중입니다..."):
            try:
                response = rag_chain.invoke(user_question)
                st.markdown("### 🤖 답변")
                st.write(response)
            except Exception as e:
                st.error(f"답변 생성 중 오류가 발생했습니다: {e}")

except FileNotFoundError:
    st.error(f"❌ '{PDF_FILE_PATH}' 파일을 찾을 수 없습니다. 파일이 소스코드와 같은 디렉토리에 있는지 확인해주세요.")
except Exception as e:
    st.error(f"오류가 발생했습니다: {e}")
