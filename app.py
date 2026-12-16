
import streamlit as st
from google import genai
from PIL import Image
from io import BytesIO
import hashlib

# ==================================================
# 1. PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="MathFlow | AI Math Assistant",
    page_icon="📐",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_NAME = "gemini-3.1-flash-lite"

# ==================================================
# 2. PREMIUM DESIGN
# ==================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Noto+Sans+KR:wght@400;500;600;700;800&display=swap');

:root {
    --primary: #6558F5;
    --primary-dark: #5145D9;
    --bg: #F7F8FC;
    --card: #FFFFFF;
    --text: #17182B;
    --muted: #777B91;
    --border: #E9EAF2;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', 'Noto Sans KR', sans-serif;
}

.stApp {
    background: var(--bg);
    color: var(--text);
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1150px;
    padding-top: 2.2rem;
    padding-bottom: 3rem;
}

section[data-testid="stSidebar"] {
    background: #FFFFFF;
    border-right: 1px solid var(--border);
}

section[data-testid="stSidebar"] .block-container {
    padding-top: 2rem;
}

h1, h2, h3, p, label, span {
    color: var(--text);
}

h1 {
    font-weight: 800 !important;
    letter-spacing: -1.5px;
}

h2, h3 {
    font-weight: 700 !important;
    letter-spacing: -0.5px;
}

.brand {
    font-size: 25px;
    font-weight: 800;
    letter-spacing: -1px;
    color: var(--primary);
}

.brand-sub {
    color: var(--muted);
    font-size: 11px;
    letter-spacing: 2px;
    font-weight: 700;
}

.hero {
    background: linear-gradient(125deg, #25234F 0%, #4641A2 58%, #7166F6 100%);
    border-radius: 24px;
    padding: 38px 38px;
    color: white;
    margin-bottom: 28px;
    position: relative;
    overflow: hidden;
}

.hero h1 {
    color: white !important;
    font-size: clamp(30px, 4vw, 43px);
    line-height: 1.2;
    margin: 12px 0;
}

.hero p {
    color: #E0DFFF !important;
    font-size: 15px;
    line-height: 1.7;
}

.hero-tag {
    display: inline-block;
    padding: 6px 12px;
    border-radius: 30px;
    background: rgba(255,255,255,0.15);
    color: white;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1px;
}

.hero-decoration {
    position: absolute;
    right: 35px;
    top: 20px;
    font-size: 105px;
    opacity: 0.12;
}

.section-label {
    color: var(--primary);
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1.7px;
    margin-bottom: 7px;
}

.section-title {
    font-size: 23px;
    font-weight: 800;
    color: var(--text);
    letter-spacing: -0.7px;
    margin-bottom: 6px;
}

.section-desc {
    font-size: 13px;
    color: var(--muted);
    margin-bottom: 18px;
}

.info-card {
    background: white;
    border: 1px solid var(--border);
    border-radius: 17px;
    padding: 19px;
    height: 100%;
}

.info-card-title {
    font-weight: 700;
    font-size: 15px;
    margin-bottom: 5px;
}

.info-card-desc {
    color: var(--muted);
    font-size: 12px;
    line-height: 1.6;
}

.stButton > button {
    background: var(--primary);
    color: white !important;
    border: 1px solid var(--primary);
    border-radius: 11px;
    font-weight: 700;
    min-height: 44px;
    transition: 0.2s ease;
}

.stButton > button:hover {
    background: var(--primary-dark);
    border-color: var(--primary-dark);
    color: white !important;
    transform: translateY(-1px);
}

.stDownloadButton > button {
    background: #242345;
    color: white !important;
    border-radius: 11px;
    border: none;
    min-height: 44px;
}

.stDownloadButton > button:hover {
    background: #3C3972;
    color: white !important;
}

div[data-testid="stTextArea"] textarea,
div[data-testid="stTextInput"] input {
    background: #FFFFFF !important;
    color: #17182B !important;
    border: 1px solid #E2E3ED !important;
    border-radius: 11px !important;
}

div[data-testid="stTextArea"] textarea:focus,
div[data-testid="stTextInput"] input:focus {
    border-color: var(--primary) !important;
    box-shadow: 0 0 0 2px rgba(101,88,245,0.1);
}

div[data-testid="stFileUploader"] {
    background: white;
    border: 1.5px dashed #C8C6EF;
    border-radius: 17px;
    padding: 18px;
}

div[data-testid="stFileUploader"] section {
    background: transparent;
}

.stAlert {
    border-radius: 12px;
}

div[data-testid="stExpander"] {
    background: white;
    border: 1px solid var(--border);
    border-radius: 12px;
}

div[data-testid="stRadio"] label {
    color: #36364B;
}

hr {
    border-color: var(--border);
}

.footer {
    text-align: center;
    padding: 30px 0 10px;
    color: #989BAE;
    font-size: 12px;
}

.small-badge {
    display: inline-block;
    padding: 5px 10px;
    border-radius: 20px;
    background: #F0EEFF;
    color: #6558F5;
    font-size: 11px;
    font-weight: 700;
}

[data-testid="stMetric"] {
    background: white;
    border: 1px solid var(--border);
    padding: 15px;
    border-radius: 14px;
}

[data-testid="stChatMessage"] {
    background: white;
    border: 1px solid var(--border);
    border-radius: 14px;
}

@media (max-width: 700px) {
    .hero {
        padding: 25px 22px;
    }
    .hero-decoration {
        right: 10px;
        font-size: 70px;
    }
    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }
}
</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. GEMINI CLIENT
# ==================================================

if "GEMINI_API_KEY" not in st.secrets:
    st.error("Gemini API 키를 설정해 주세요.")
    st.stop()

@st.cache_resource
def initialize_client(api_key):
    return genai.Client(api_key=api_key)

try:
    client = initialize_client(st.secrets["GEMINI_API_KEY"])
except Exception as e:
    st.error(f"Gemini 연결 오류: {e}")
    st.stop()


# ==================================================
# 4. SESSION STATE
# ==================================================

defaults = {
    "image_bytes": None,
    "recognized_text": "",
    "solution": "",
    "verification": "",
    "history": [],
    "chat_history": [],
    "problem_confirmed": False,
    "upload_key": 0,
    "mode": "상세 풀이"
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==================================================
# 5. AI FUNCTIONS
# ==================================================

def ask_gemini(contents):
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=contents
    )

    if not response.text or not response.text.strip():
        raise ValueError("AI가 답변을 생성하지 못했습니다.")

    return response.text


def get_image():
    if not st.session_state.image_bytes:
        return None

    return Image.open(
        BytesIO(st.session_state.image_bytes)
    ).convert("RGB")


def recognize_problem(image):
    prompt = """
너는 수학 문제를 정확하게 판독하는 전문가야.

사진 속 문제를 텍스트로 변환해.

특히 다음을 주의해.
- 숫자와 연산 기호
- 분수의 분자와 분모
- 지수와 루트
- 괄호와 부등호
- 도형의 길이와 각도
- 그래프와 표의 조건

읽을 수 없는 부분은 추측하지 마.

다음 형식으로 작성해.

[인식한 문제]
[주어진 조건]
[구해야 하는 것]
[인식 주의사항]

사진에 없는 조건은 만들지 마.
"""

    return ask_gemini([image, prompt])


def solve_problem(problem, mode, image=None):

    prompts = {
        "상세 풀이": """
문제를 정확하고 자세하게 풀어 줘.

1. 문제 분석
2. 주어진 조건
3. 핵심 수학 개념
4. 사용 공식
5. 단계별 풀이
6. 계산 과정
7. 최종 정답

계산을 생략하지 마.
""",

        "힌트": """
정답을 바로 공개하지 말고 단계별 힌트를 줘.
사용해야 할 개념과 접근 방법을 설명해.
""",

        "다른 풀이": """
기존 풀이와 다른 접근 방법으로 문제를 풀어 줘.
사용 개념, 단계별 풀이, 최종 답을 포함해.
""",

        "유사 문제": """
원래 문제의 핵심 개념을 활용한 유사 문제 3개를 만들어.
각 문제의 정답과 핵심 개념도 포함해.
""",

        "이해 확인 퀴즈": """
원래 문제의 개념을 확인할 수 있는 퀴즈 3개를 만들어.
각 퀴즈에 정답과 해설을 포함해.
"""
    }

    prompt = f"""
{prompts[mode]}

[사용자가 확인한 문제]
{problem}

문제에 없는 조건을 추측하지 마.
수학적으로 성립하는 풀이만 작성해.
한국어로 친절하게 설명해.
"""

    contents = []

    if image is not None:
        contents.append(image)

    contents.append(prompt)

    return ask_gemini(contents)


def verify_solution(problem, solution, image=None):

    prompt = f"""
너는 독립적인 수학 검산 담당자야.

[문제]
{problem}

[AI 풀이]
{solution}

다음 내용을 확인해.

1. 조건을 정확히 사용했는가?
2. 공식과 개념이 올바른가?
3. 계산 오류가 있는가?
4. 논리적 오류가 있는가?
5. 최종 답이 조건을 만족하는가?

가능하면 다른 방법으로도 확인해.

다음 형식으로 답해.

[검산 결과]
정상 / 오류 발견 / 검증 불가

[확인한 내용]
[발견한 오류]
[수정된 풀이]
[최종 정답]

검증하지 못한 부분을 검증 완료라고 표현하지 마.
무조건 정답이라고 판단하지 마.
"""

    contents = []

    if image is not None:
        contents.append(image)

    contents.append(prompt)

    return ask_gemini(contents)


# ==================================================
# 6. SIDEBAR
# ==================================================

with st.sidebar:

    st.markdown(
        '<div class="brand">📐 MathFlow</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="brand-sub">AI MATH ASSISTANT</div>',
        unsafe_allow_html=True
    )

    st.write("")
    st.divider()

    st.markdown("### 🎯 학습 모드")

    modes = [
        "상세 풀이",
        "힌트",
        "다른 풀이",
        "유사 문제",
        "이해 확인 퀴즈"
    ]

    selected_mode = st.radio(
        "원하는 학습 방식을 선택하세요.",
        modes,
        index=modes.index(st.session_state.mode),
        label_visibility="collapsed"
    )

    if selected_mode != st.session_state.mode:
        st.session_state.mode = selected_mode
        st.rerun()

    st.divider()

    st.markdown("### 🕘 최근 풀이")

    if st.session_state.history:

        for i, item in enumerate(
            reversed(st.session_state.history)
        ):

            if st.button(
                item["title"],
                key=f"history_{i}",
                use_container_width=True
            ):
                st.session_state.recognized_text = item["problem"]
                st.session_state.solution = item["solution"]
                st.session_state.verification = item["verification"]
                st.session_state.image_bytes = item["image"]
                st.session_state.problem_confirmed = True
                st.session_state.chat_history = []
                st.rerun()

        if st.button("기록 삭제", use_container_width=True):
            st.session_state.history = []
            st.rerun()

    else:
        st.caption("아직 풀이 기록이 없습니다.")

    st.divider()

    st.markdown("### ✨ MathFlow")
    st.caption("Learn smarter. Solve better.")
    st.caption("기록은 현재 접속 세션에만 저장됩니다.")


# ==================================================
# 7. MAIN HERO
# ==================================================

st.markdown("""
<div class="hero">
    <div class="hero-decoration">∑</div>
    <div class="hero-tag">AI POWERED LEARNING</div>
    <h1>Math becomes<br>easier with AI.</h1>
    <p>
        복잡한 수학 문제도 차근차근.<br>
        MathFlow가 문제 인식부터 풀이와 검산까지 도와드립니다.
    </p>
</div>
""", unsafe_allow_html=True)


# ==================================================
# 8. FEATURE CARDS
# ==================================================

col1, col2, col3 = st.columns(3)

features = [
    ("01", "스마트 인식", "사진 속 수학 문제와 수식을 분석합니다."),
    ("02", "단계별 풀이", "핵심 개념부터 정답까지 설명합니다."),
    ("03", "AI 검산", "별도 요청으로 풀이의 오류를 점검합니다.")
]

for col, feature in zip([col1, col2, col3], features):
    with col:
        st.markdown(f"""
        <div class="info-card">
            <div class="section-label">{feature[0]}</div>
            <div class="info-card-title">{feature[1]}</div>
            <div class="info-card-desc">{feature[2]}</div>
        </div>
        """, unsafe_allow_html=True)

st.write("")


# ==================================================
# 9. IMAGE UPLOAD
# ==================================================

st.markdown(
    '<div class="section-label">STEP 01 · UPLOAD</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-title">수학 문제를 업로드하세요</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-desc">'
    'PNG, JPG, JPEG 형식의 문제 사진을 지원합니다.'
    '</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "문제 사진 선택",
    type=["png", "jpg", "jpeg"],
    key=f"uploader_{st.session_state.upload_key}"
)

if uploaded_file is not None:

    new_bytes = uploaded_file.getvalue()

    new_hash = hashlib.sha256(new_bytes).hexdigest()

    if st.session_state.get("image_hash") != new_hash:

        st.session_state.image_bytes = new_bytes
        st.session_state.image_hash = new_hash
        st.session_state.recognized_text = ""
        st.session_state.solution = ""
        st.session_state.verification = ""
        st.session_state.problem_confirmed = False
        st.session_state.chat_history = []

if st.session_state.image_bytes:

    image = get_image()

    st.image(
        image,
        caption="업로드된 문제 이미지",
        use_container_width=True
    )

    left, right = st.columns(2)

    with left:
        if st.button(
            "🔍 문제 인식하기",
            use_container_width=True
        ):

            try:
                with st.spinner("AI가 문제를 분석하고 있습니다..."):

                    st.session_state.recognized_text = (
                        recognize_problem(image)
                    )

                    st.session_state.problem_confirmed = False
                    st.session_state.solution = ""
                    st.session_state.verification = ""

                st.success("문제 인식 완료!")

            except Exception as e:
                st.error(f"인식 오류: {e}")

    with right:
        if st.button(
            "새 문제 시작",
            use_container_width=True
        ):

            for key in [
                "image_bytes",
                "recognized_text",
                "solution",
                "verification"
            ]:
                st.session_state[key] = None if key == "image_bytes" else ""

            st.session_state.problem_confirmed = False
            st.session_state.chat_history = []
            st.session_state.image_hash = None
            st.session_state.upload_key += 1
            st.rerun()


# ==================================================
# 10. PROBLEM CONFIRMATION
# ==================================================

if st.session_state.recognized_text:

    st.divider()

    st.markdown(
        '<div class="section-label">STEP 02 · REVIEW</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-title">인식된 문제를 확인하세요</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "AI가 잘못 읽은 숫자, 수식, 조건이 있다면 직접 수정할 수 있습니다."
    )

    edited_problem = st.text_area(
        "문제 내용",
        value=st.session_state.recognized_text,
        height=220,
        key="problem_editor"
    )

    if st.button(
        "✓ 문제 확인 완료",
        use_container_width=True
    ):

        if edited_problem.strip():

            st.session_state.recognized_text = edited_problem
            st.session_state.problem_confirmed = True
            st.success("문제가 확인되었습니다!")

        else:
            st.warning("문제 내용을 입력해 주세요.")


# ==================================================
# 11. SOLVE
# ==================================================

if st.session_state.problem_confirmed:

    st.divider()

    st.markdown(
        '<div class="section-label">STEP 03 · SOLVE</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-title">AI 풀이를 시작하세요</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f'<span class="small-badge">선택 모드: {st.session_state.mode}</span>',
        unsafe_allow_html=True
    )

    st.write("")

    if st.button(
        "✨ MathFlow로 풀이 시작하기",
        use_container_width=True
    ):

        image = get_image()

        try:

            with st.spinner("AI가 문제를 해결하고 있습니다..."):

                solution = solve_problem(
                    st.session_state.recognized_text,
                    st.session_state.mode,
                    image
                )

                st.session_state.solution = solution
                st.session_state.verification = ""

            if st.session_state.mode in ["상세 풀이", "다른 풀이"]:

                with st.spinner("별도의 AI 요청으로 풀이를 검산하고 있습니다..."):

                    st.session_state.verification = verify_solution(
                        st.session_state.recognized_text,
                        solution,
                        image
                    )

            st.session_state.chat_history = []

            st.session_state.history.append({
                "title": (
                    f"{st.session_state.mode} "
                    f"#{len(st.session_state.history) + 1}"
                ),
                "problem": st.session_state.recognized_text,
                "solution": st.session_state.solution,
                "verification": st.session_state.verification,
                "image": st.session_state.image_bytes
            })

            st.session_state.history = (
                st.session_state.history[-20:]
            )

            st.success("풀이가 완료되었습니다!")

        except Exception as e:
            st.error(f"AI 처리 오류: {e}")


# ==================================================
# 12. RESULTS
# ==================================================

if st.session_state.solution:

    st.divider()

    st.markdown(
        '<div class="section-label">STEP 04 · RESULT</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-title">풀이 결과</div>',
        unsafe_allow_html=True
    )

    st.markdown(st.session_state.solution)

    if st.session_state.verification:

        st.write("")

        st.markdown(
            '<div class="section-title">🔎 AI 검산 리포트</div>',
            unsafe_allow_html=True
        )

        st.info(
            "검산은 별도의 AI 요청으로 수행됩니다. "
            "완벽한 독립 수학 검증을 보장하지는 않습니다."
        )

        st.markdown(st.session_state.verification)

    full_result = (
        "# MathFlow AI Math Solution\n\n"
        "## 인식한 문제\n"
        + st.session_state.recognized_text
        + "\n\n## 풀이\n"
        + st.session_state.solution
        + "\n\n## 검산\n"
        + st.session_state.verification
    )

    st.download_button(
        "📥 해설 다운로드",
        data=full_result,
        file_name="MathFlow_수학해설.md",
        mime="text/markdown",
        use_container_width=True
    )

    with st.expander("📋 전체 해설 텍스트 보기"):
        st.code(full_result, language="markdown")


# ==================================================
# 13. FOLLOW-UP CHAT
# ==================================================

if st.session_state.solution:

    st.divider()

    st.markdown(
        '<div class="section-label">ASK MATHFLOW</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-title">더 궁금한 점이 있나요?</div>',
        unsafe_allow_html=True
    )

    st.caption("풀이 과정이나 수학 개념에 대해 자유롭게 질문하세요.")

    for chat in st.session_state.chat_history:

        with st.chat_message("user"):
            st.write(chat["question"])

        with st.chat_message("assistant"):
            st.markdown(chat["answer"])

    with st.form("question_form", clear_on_submit=True):

        question = st.text_input(
            "질문 입력",
            placeholder="예: 이 공식을 사용하는 이유가 궁금해요."
        )

        submitted = st.form_submit_button(
            "질문 보내기 →",
            use_container_width=True
        )

    if submitted:

        if not question.strip():
            st.warning("질문을 입력해 주세요.")

        else:

            prompt = f"""
너는 친절한 수학 전문 선생님이야.

[문제]
{st.session_state.recognized_text}

[기존 풀이]
{st.session_state.solution}

[질문]
{question}

기존 문제와 풀이를 참고해서 정확하게 답해.
모르는 내용은 추측하지 마.
한국어로 이해하기 쉽게 설명해.
"""

            try:

                with st.spinner("답변을 작성하고 있습니다..."):

                    answer = ask_gemini([prompt])

                    st.session_state.chat_history.append({
                        "question": question,
                        "answer": answer
                    })

                st.rerun()

            except Exception as e:
                st.error(f"질문 오류: {e}")


# ==================================================
# 14. FOOTER
# ==================================================

st.write("")
st.divider()

st.markdown("""
<div class="footer">
    <div style="font-size:18px; font-weight:800; color:#6558F5;">
        📐 MathFlow
    </div>
    <div style="margin-top:8px;">
        Learn smarter. Solve better.
    </div>
    <div style="margin-top:5px;">
        Powered by Gemini AI
    </div>
</div>
""", unsafe_allow_html=True)
