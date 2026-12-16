
import os
import time
from datetime import datetime

import streamlit as st
from PIL import Image, ImageOps
from google import genai


# =====================================================
# 1. 기본 설정
# =====================================================

APP_NAME = "MathFlow"
MODEL_NAME = "gemini-3.1-flash-lite"

st.set_page_config(
    page_title="MathFlow | AI Math Assistant",
    page_icon="∑",
    layout="wide"
)


# =====================================================
# 2. 디자인
# =====================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Noto+Sans+KR:wght@400;500;600;700;800&display=swap');

:root {
    --primary: #6657D9;
    --text: #20243A;
    --muted: #778097;
    --line: #E9EAF2;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', 'Noto Sans KR', sans-serif;
    color: var(--text);
}

.stApp {
    background: #F5F6FA;
}

.block-container {
    max-width: 1240px;
    padding-top: 1.7rem;
    padding-bottom: 3rem;
}

.hero {
    background: linear-gradient(120deg, #171B3B, #383879, #7160D1);
    border-radius: 23px;
    padding: 34px 38px;
    margin-bottom: 22px;
    box-shadow: 0 12px 30px rgba(36, 34, 93, .13);
}

.hero-label {
    color: #D3CEFF;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2px;
}

.hero h1 {
    color: white !important;
    font-size: 39px !important;
    font-weight: 800 !important;
    margin: 9px 0 3px 0;
}

.hero p {
    color: #E2E3FF !important;
    font-size: 14px;
    margin: 5px 0 0 0;
}

.feature-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
    margin: 18px 0 24px 0;
}

.feature-card {
    background: white;
    border: 1px solid #E9EAF2;
    border-radius: 15px;
    padding: 16px;
    min-height: 105px;
}

.feature-icon {
    font-size: 20px;
    margin-bottom: 8px;
}

.feature-title {
    color: #252A43;
    font-size: 13px;
    font-weight: 800;
}

.feature-desc {
    color: #626B82;
    font-size: 11px;
    margin-top: 4px;
}

.panel {
    background: white;
    border: 1px solid #E9EAF2;
    border-radius: 18px;
    padding: 21px;
    margin-bottom: 16px;
}

.panel-title {
    color: #252A43;
    font-size: 16px;
    font-weight: 800;
}

.panel-caption {
    color: #626B82;
    font-size: 12px;
    margin-top: 5px;
    margin-bottom: 15px;
}

div[data-testid="stFileUploader"] {
    background: #FAFAFE;
    border: 1px dashed #BFC0E0;
    border-radius: 13px;
    padding: 12px;
}

div[data-testid="stFileUploader"] label {
    color: #343B55 !important;
    font-weight: 700 !important;
}

div.stButton > button {
    background: linear-gradient(110deg, #5548BB, #7765DA);
    color: white;
    border: none;
    border-radius: 12px;
    min-height: 46px;
    font-weight: 800;
}

div.stButton > button:hover {
    color: white;
    background: #45399F;
    border: none;
}

.result-panel, .chat-panel {
    background: white;
    border: 1px solid #E9EAF2;
    border-radius: 18px;
    padding: 23px;
    margin-top: 18px;
}

.status-chip {
    display: inline-block;
    padding: 6px 11px;
    border-radius: 30px;
    background: #F0EDFF;
    color: #5748B0;
    font-size: 11px;
    font-weight: 800;
    margin: 3px 3px 3px 0;
}

.answer-highlight {
    background: #F1EEFF;
    border: 1px solid #E2DCFF;
    border-radius: 13px;
    padding: 14px 17px;
    color: #45389C;
    font-weight: 700;
    margin: 15px 0;
}

.stMarkdown, .stMarkdown p, .stMarkdown li {
    color: #252C43;
}

.footer {
    text-align: center;
    color: #737D92;
    font-size: 11px;
    margin-top: 35px;
}

@media(max-width: 700px) {
    .hero {
        padding: 25px 22px;
    }
    .hero h1 {
        font-size: 30px !important;
    }
    .feature-grid {
        grid-template-columns: repeat(2, 1fr);
    }
    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. API 설정
# =====================================================

def get_api_key():
    try:
        key = st.secrets.get("GEMINI_API_KEY", "")
        if key:
            return key
    except Exception:
        pass

    return os.getenv("GEMINI_API_KEY", "")


@st.cache_resource
def get_client(api_key):
    return genai.Client(api_key=api_key)


# =====================================================
# 4. 이미지 처리
# =====================================================

def load_problem_image(uploaded_file):
    image = Image.open(uploaded_file)
    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")

    if max(image.size) > 1800:
        image.thumbnail((1800, 1800))

    return image


# =====================================================
# 5. AI 호출
# =====================================================

def ask_gemini(client, image, prompt):
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=[image, prompt]
    )

    answer = getattr(response, "text", None)

    if not answer or not answer.strip():
        raise RuntimeError("AI가 답변을 생성하지 못했습니다.")

    return answer.strip()


# =====================================================
# 6. 문제 풀이 프롬프트
# =====================================================

SOLVER_PROMPT = """
너는 수학 문제를 해결하는 전문 수학 AI다.

첨부된 사진의 문제를 직접 읽고 해결하라.

[문제 해석]
- 문제의 모든 조건과 수식을 확인한다.
- 함수, 변수, 구간, 집합의 정의를 정확히 구분한다.
- 문제에 없는 조건을 임의로 추가하지 않는다.
- 이미지가 불명확하면 추측하지 않는다.

[수학적 논리]
- 집합과 영역을 혼동하지 않는다.
- 직선들의 합집합은 각 직선 위의 점들의 집합이다.
- 접선들의 합집합을 접선들이 둘러싸는 영역으로 해석하지 않는다.
- 점의 집합 포함 여부는 집합의 정의에 직접 대입한다.
- 매개변수로 정의된 집합은 해당 점을 만드는 매개변수가 존재하는지 확인한다.
- 최솟값의 하한뿐 아니라 실제 달성 여부도 확인한다.

[풀이]
- 문제에 적합한 방법으로 해결한다.
- 중요한 계산 과정을 생략하지 않는다.
- 정의역과 경계 조건을 확인한다.
- 최종 답을 원래 조건에 대입해 확인한다.
- 풀 수 없으면 억지로 답을 만들지 않는다.

한국어로 자세히 설명하고 마지막에 최종 답을 표시하라.
"""


# =====================================================
# 7. 검토 프롬프트
# =====================================================

REVIEW_PROMPT = """
너는 기존 풀이를 무조건 믿지 않는 독립적인 수학 검토자다.

원본 문제 이미지와 풀이를 비교하라.

다음 항목을 검토한다.

1. 문제의 조건을 정확히 읽었는가?
2. 수학적 정의를 잘못 해석하지 않았는가?
3. 집합과 영역을 혼동하지 않았는가?
4. 점의 포함 여부를 실제로 확인했는가?
5. 계산과 미분이 정확한가?
6. 정의역과 경계 조건을 확인했는가?
7. 최솟값이 실제로 달성되는가?
8. 최종 답이 문제의 요구와 일치하는가?

반드시 첫 줄에 다음 중 하나를 출력하라.

판정: PASS
판정: REVISE
판정: UNCERTAIN

PASS는 구체적인 오류가 발견되지 않은 경우에만 사용한다.
REVISE는 오류가 확인된 경우에 사용한다.
UNCERTAIN은 검토 근거가 부족한 경우에 사용한다.

이후 오류와 수정할 부분을 설명하라.
"""


# =====================================================
# 8. 수정 프롬프트
# =====================================================

REPAIR_PROMPT = """
원본 문제와 기존 풀이, 검토 결과를 참고해 문제를 다시 해결하라.

- 기존 풀이의 잘못된 전제를 그대로 사용하지 않는다.
- 원본 문제의 정의를 먼저 확인한다.
- 집합과 영역의 의미를 구분한다.
- 점의 포함 여부를 실제 수식으로 확인한다.
- 계산을 다시 수행한다.
- 최솟값의 달성 여부를 확인한다.
- 검토에서 지적된 오류를 해결한다.
- 근거가 부족하면 답을 억지로 만들지 않는다.

한국어로 완성된 풀이만 출력하라.
"""


# =====================================================
# 9. 문제 풀이 엔진
# =====================================================

def solve_problem(client, image, level, explanation):

    start_time = time.perf_counter()

    settings = f"""
    수학 수준: {level}
    설명 방식: {explanation}
    """

    first_solution = ask_gemini(
        client,
        image,
        SOLVER_PROMPT + "\n" + settings
    )

    review = ask_gemini(
        client,
        image,
        REVIEW_PROMPT
        + "\n\n[검토할 풀이]\n"
        + first_solution
    )

    first_line = review.splitlines()[0].strip().upper()

    if "REVISE" in first_line:

        final_solution = ask_gemini(
            client,
            image,
            REPAIR_PROMPT
            + "\n\n[기존 풀이]\n"
            + first_solution
            + "\n\n[검토 결과]\n"
            + review
        )

        status = "오류 수정 후 풀이 생성"
        confidence = "수정 완료 · 정답 보장 아님"

    elif "PASS" in first_line:

        final_solution = first_solution
        status = "별도 논리 검토 완료"
        confidence = "검토 통과 · 정답 보장 아님"

    else:

        final_solution = first_solution
        status = "검토 결과 불확실"
        confidence = "정확성 확인 필요"

    elapsed = round(time.perf_counter() - start_time, 2)

    return {
        "solution": final_solution,
        "status": status,
        "confidence": confidence,
        "elapsed": elapsed,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M")
    }


# =====================================================
# 10. AI 질문 기능
# =====================================================

def ask_about_problem(client, image, question, solution, chat_history):

    conversation = ""

    for message in chat_history[-8:]:
        role = "사용자" if message["role"] == "user" else "AI"
        conversation += f"\n{role}: {message['content']}"

    if solution:
        solution_context = solution
    else:
        solution_context = "아직 생성된 풀이가 없습니다."

    prompt = f"""
너는 MathFlow의 수학 질문 도우미다.

사용자가 업로드한 원본 수학 문제 이미지와 아래 풀이를 참고하여
사용자의 질문에 답하라.

[현재 문제의 풀이]
{solution_context}

[이전 대화]
{conversation}

[사용자의 새 질문]
{question}

[답변 규칙]

1. 한국어로 친절하고 명확하게 답한다.
2. 사용자가 질문한 부분에 집중한다.
3. 수학적 근거와 계산 과정을 설명한다.
4. 필요한 경우 작은 예시를 들어 설명한다.
5. 기존 풀이에 오류가 있다고 판단하면 솔직하게 지적한다.
6. 기존 풀이가 틀렸을 가능성이 있으면 그대로 옹호하지 않는다.
7. 원본 이미지의 조건을 우선한다.
8. 모르는 내용은 아는 척하지 않는다.
9. 사용자가 다른 풀이를 요청하면 다른 접근법을 제시한다.
10. 질문에 직접 답하고 불필요하게 전체 풀이를 반복하지 않는다.
"""

    return ask_gemini(client, image, prompt)


# =====================================================
# 11. 세션 상태
# =====================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "result" not in st.session_state:
    st.session_state.result = None

if "problem_image" not in st.session_state:
    st.session_state.problem_image = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "last_upload_name" not in st.session_state:
    st.session_state.last_upload_name = None


# =====================================================
# 12. 헤더
# =====================================================

st.markdown("""
<div class="hero">
    <div class="hero-label">AI POWERED MATH ASSISTANT</div>
    <h1>MathFlow ∑</h1>
    <p>Learn smarter. Solve better.</p>
    <p>AI가 수학 문제를 풀고, 검토하고, 질문에도 답해 드립니다.</p>
</div>
""", unsafe_allow_html=True)


# =====================================================
# 13. 기능 소개
# =====================================================

st.markdown("""
<div class="feature-grid">
    <div class="feature-card">
        <div class="feature-icon">📷</div>
        <div class="feature-title">문제 이미지 인식</div>
        <div class="feature-desc">사진에서 수식과 조건 추출</div>
    </div>
    <div class="feature-card">
        <div class="feature-icon">🧠</div>
        <div class="feature-title">AI 수학 풀이</div>
        <div class="feature-desc">단계별 풀이 과정 생성</div>
    </div>
    <div class="feature-card">
        <div class="feature-icon">⚖️</div>
        <div class="feature-title">논리 오류 검토</div>
        <div class="feature-desc">별도 AI 검토 과정</div>
    </div>
    <div class="feature-card">
        <div class="feature-icon">💬</div>
        <div class="feature-title">AI에게 질문</div>
        <div class="feature-desc">풀이에 대해 자유롭게 질문</div>
    </div>
</div>
""", unsafe_allow_html=True)


# =====================================================
# 14. 업로드 및 설정
# =====================================================

left, right = st.columns([1.15, 0.85], gap="large")

with left:

    st.markdown("""
    <div class="panel">
        <div class="panel-title">📷 문제 업로드</div>
        <div class="panel-caption">
            PNG, JPG, JPEG, WEBP 이미지 지원
        </div>
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "수학 문제 이미지",
        type=["png", "jpg", "jpeg", "webp"],
        label_visibility="collapsed"
    )

    if uploaded_file:

        if st.session_state.last_upload_name != uploaded_file.name:

            st.session_state.result = None
            st.session_state.chat_history = []
            st.session_state.last_upload_name = uploaded_file.name

        try:
            problem_image = load_problem_image(uploaded_file)
            st.session_state.problem_image = problem_image

            st.image(
                problem_image,
                caption="업로드된 문제",
                use_container_width=True
            )

        except Exception as e:
            st.error(f"이미지 오류: {e}")


with right:

    st.markdown("""
    <div class="panel">
        <div class="panel-title">⚙️ 풀이 설정</div>
        <div class="panel-caption">
            원하는 수준과 설명 방식을 선택하세요.
        </div>
    </div>
    """, unsafe_allow_html=True)

    level = st.selectbox(
        "수학 수준",
        ["전체", "중학교", "고등학교", "대학교"]
    )

    explanation = st.selectbox(
        "설명 방식",
        ["자세하게", "핵심 위주", "개념부터 설명"]
    )

    st.markdown("""
    <div style="
        background:#F0EEFF;
        border:1px solid #E5E0FF;
        border-radius:13px;
        padding:15px;
        margin-top:15px;">
        <div style="font-weight:800;color:#5144A8;font-size:13px;">
            ✦ AI 질문 기능
        </div>
        <div style="font-size:12px;color:#514D72;margin-top:6px;">
            풀이가 끝난 뒤 궁금한 부분을 자유롭게 질문할 수 있습니다.
        </div>
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# 15. 풀이 실행
# =====================================================

api_key = get_api_key()

if not api_key:
    st.error(
        "Gemini API 키가 설정되지 않았습니다. "
        ".streamlit/secrets.toml 파일을 확인하세요."
    )

st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

solve_clicked = st.button(
    "✦ 문제 풀이 시작하기",
    use_container_width=True,
    disabled=(
        st.session_state.problem_image is None
        or not api_key
    )
)

if solve_clicked:

    try:
        client = get_client(api_key)

        with st.spinner("문제를 풀고 논리적 오류를 검토하고 있습니다..."):

            result = solve_problem(
                client,
                st.session_state.problem_image,
                level,
                explanation
            )

        st.session_state.result = result
        st.session_state.chat_history = []

        st.session_state.history.insert(
            0,
            {
                "created_at": result["created_at"],
                "status": result["status"],
                "elapsed": result["elapsed"],
                "solution": result["solution"]
            }
        )

        st.session_state.history = st.session_state.history[:10]

        st.success("풀이가 완성되었습니다.")

    except Exception as e:
        st.error(f"풀이 중 오류가 발생했습니다: {e}")


# =====================================================
# 16. 풀이 결과
# =====================================================

result = st.session_state.result

if result:

    st.markdown("""
    <div class="result-panel">
        <div class="panel-title">📘 풀이 결과</div>
        <div class="panel-caption">
            생성된 풀이와 별도 검토 결과입니다.
        </div>
    """, unsafe_allow_html=True)

    st.markdown(
        f'<span class="status-chip">{result["status"]}</span>'
        f'<span class="status-chip">{result["confidence"]}</span>'
        f'<span class="status-chip">⏱ {result["elapsed"]}초</span>',
        unsafe_allow_html=True
    )

    st.markdown("---")
    st.markdown(result["solution"])
    st.markdown("</div>", unsafe_allow_html=True)

    st.download_button(
        "⬇️ 풀이 다운로드",
        data=result["solution"],
        file_name="MathFlow_solution.md",
        mime="text/markdown",
        use_container_width=True
    )


# =====================================================
# 17. AI 질문 영역
# =====================================================

if st.session_state.problem_image is not None:

    st.markdown("""
    <div class="chat-panel">
        <div class="panel-title">💬 AI에게 질문하기</div>
        <div class="panel-caption">
            문제나 풀이 과정에 대해 궁금한 점을 질문해 보세요.
            AI가 원본 이미지와 대화 내용을 참고합니다.
        </div>
    </div>
    """, unsafe_allow_html=True)

    if not st.session_state.chat_history:

        st.info(
            "예시: '이 부분을 더 자세히 설명해 줘' "
            "또는 '다른 풀이 방법도 알려줘.'"
        )

    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    user_question = st.chat_input(
        "수학 문제에 대해 궁금한 점을 질문하세요..."
    )

    if user_question:

        st.session_state.chat_history.append({
            "role": "user",
            "content": user_question
        })

        with st.chat_message("user"):
            st.markdown(user_question)

        try:

            client = get_client(api_key)

            with st.chat_message("assistant"):

                with st.spinner("질문에 답변하고 있습니다..."):

                    answer = ask_about_problem(
                        client,
                        st.session_state.problem_image,
                        user_question,
                        (
                            result["solution"]
                            if result
                            else None
                        ),
                        st.session_state.chat_history[:-1]
                    )

                st.markdown(answer)

            st.session_state.chat_history.append({
                "role": "assistant",
                "content": answer
            })

        except Exception as e:

            error_message = f"답변 생성 중 오류가 발생했습니다: {e}"

            st.error(error_message)

            st.session_state.chat_history.append({
                "role": "assistant",
                "content": error_message
            })


    if st.session_state.chat_history:

        if st.button("🗑️ 질문 대화 초기화"):
            st.session_state.chat_history = []
            st.rerun()


# =====================================================
# 18. 최근 기록
# =====================================================

with st.expander("📚 최근 풀이 기록"):

    if st.session_state.history:

        for index, item in enumerate(st.session_state.history):

            st.markdown(
                f"**{index + 1}. {item['created_at']}**  \n"
                f"{item['status']} · {item['elapsed']}초"
            )

            with st.expander(f"풀이 {index + 1} 확인"):
                st.markdown(item["solution"])

            st.divider()

    else:
        st.caption("아직 풀이 기록이 없습니다.")


# =====================================================
# 19. 푸터
# =====================================================

st.markdown("""
<div class="footer">
    MathFlow · AI Math Assistant<br>
    Learn smarter. Solve better.
</div>
""", unsafe_allow_html=True)
