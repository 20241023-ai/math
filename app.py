
import os
import re
import time
from io import BytesIO

import streamlit as st
from PIL import Image, ImageOps
from google import genai


# =========================================================
# 1. 기본 설정
# =========================================================

APP_NAME = "MathFlow"
MODEL_NAME = "gemini-3.1-flash-lite"

st.set_page_config(
    page_title="MathFlow | AI Math Assistant",
    page_icon="∑",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# =========================================================
# 2. 디자인
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Noto+Sans+KR:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', 'Noto Sans KR', sans-serif;
    color: #182033;
}

.stApp {
    background: #F5F6FA;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 4rem;
}

.hero {
    background: linear-gradient(120deg, #171B3B 0%, #373A79 55%, #6554B8 100%);
    border-radius: 24px;
    padding: 34px 38px;
    color: white;
    margin-bottom: 24px;
    box-shadow: 0 12px 35px rgba(43, 43, 100, 0.16);
}

.hero h1 {
    color: white !important;
    font-size: 38px !important;
    font-weight: 800 !important;
    margin: 0;
    letter-spacing: -1.5px;
}

.hero p {
    color: #E2E4FF !important;
    font-size: 15px;
    margin: 8px 0 0 0;
}

.hero-tag {
    display: inline-block;
    background: rgba(255,255,255,0.13);
    border: 1px solid rgba(255,255,255,0.2);
    border-radius: 30px;
    padding: 6px 12px;
    color: #FFFFFF;
    font-size: 12px;
    font-weight: 600;
    margin-bottom: 13px;
}

.section-title {
    font-size: 19px;
    font-weight: 800;
    color: #202641;
    margin: 10px 0 13px 0;
}

.feature-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
    margin: 18px 0 25px 0;
}

.feature {
    background: white;
    border: 1px solid #E8EAF2;
    border-radius: 15px;
    padding: 16px;
    min-height: 95px;
}

.feature-icon {
    font-size: 19px;
    margin-bottom: 7px;
}

.feature-name {
    font-size: 13px;
    font-weight: 800;
    color: #252B45;
}

.feature-desc {
    font-size: 11px;
    color: #727B91;
    margin-top: 4px;
}

.panel {
    background: white;
    border: 1px solid #E7E9F1;
    border-radius: 19px;
    padding: 22px;
    margin-bottom: 18px;
    box-shadow: 0 4px 15px rgba(30, 35, 70, 0.035);
}

.panel-title {
    font-size: 17px;
    font-weight: 800;
    color: #202641;
    margin-bottom: 5px;
}

.panel-sub {
    color: #778096;
    font-size: 12px;
    margin-bottom: 15px;
}

.result-card {
    background: white;
    border: 1px solid #E6E8F0;
    border-radius: 18px;
    padding: 25px;
    margin-top: 18px;
}

.answer-card {
    background: linear-gradient(120deg, #F0EDFF, #F7F5FF);
    border: 1px solid #E2DCFF;
    border-radius: 15px;
    padding: 19px 22px;
    margin: 15px 0 22px 0;
}

.answer-label {
    font-size: 12px;
    font-weight: 700;
    color: #6C5BC0;
    margin-bottom: 5px;
}

.answer-text {
    font-size: 25px;
    font-weight: 800;
    color: #33276F;
}

div.stButton > button {
    background: linear-gradient(110deg, #5145B5, #7563D6);
    color: white;
    border: none;
    border-radius: 12px;
    font-weight: 800;
    min-height: 48px;
    transition: 0.2s;
}

div.stButton > button:hover {
    background: linear-gradient(110deg, #403594, #6250C4);
    color: white;
    border: none;
    transform: translateY(-1px);
}

.stDownloadButton button {
    border-radius: 11px !important;
    font-weight: 700 !important;
    min-height: 43px !important;
}

div[data-testid="stFileUploader"] {
    background: #FAFAFE;
    border: 1px dashed #BFC0E0;
    border-radius: 14px;
    padding: 12px;
}

div[data-testid="stFileUploader"] label {
    color: #343B55 !important;
    font-weight: 700 !important;
}

.stMarkdown, .stMarkdown p, .stMarkdown li {
    color: #283047;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
}

.stTabs [data-baseweb="tab"] {
    border-radius: 9px;
    font-weight: 700;
}

div[data-testid="stAlert"] {
    border-radius: 12px;
}

.footer {
    text-align: center;
    color: #9299AA;
    font-size: 11px;
    margin-top: 35px;
}

@media(max-width: 700px) {
    .hero { padding: 25px 22px; }
    .hero h1 { font-size: 29px !important; }
    .feature-grid { grid-template-columns: repeat(2, 1fr); }
    .block-container { padding-left: 1rem; padding-right: 1rem; }
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. Gemini 클라이언트
# =========================================================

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


def call_gemini(client, image, prompt):
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=[image, prompt]
    )

    result = getattr(response, "text", None)

    if not result or not result.strip():
        raise ValueError("AI가 빈 답변을 반환했습니다.")

    return result.strip()


# =========================================================
# 4. 이미지 처리
# =========================================================

def prepare_image(uploaded_file):
    image = Image.open(uploaded_file)
    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")

    # 지나치게 큰 이미지는 적절한 크기로 축소
    max_size = 1800

    if max(image.size) > max_size:
        image.thumbnail((max_size, max_size))

    return image


# =========================================================
# 5. 풀이 생성 프롬프트
# =========================================================

SOLVER_PROMPT = """
너는 수학 문제를 정확하게 해결하는 전문 수학 풀이 AI다.

첨부된 문제 이미지를 직접 읽고 문제를 해결하라.

[가장 중요한 원칙: 수학적 정의와 논리]

1. 문제에서 정의한 대상의 의미를 임의로 바꾸지 마라.
2. 집합의 정의와 집합이 나타내는 영역을 반드시 구분하라.
3. 직선들의 합집합은 직선 위의 점들만 포함한다.
   직선들이 둘러싸는 영역이나 직선 위쪽의 반평면 전체가 아니다.
4. 곡선의 접선 전체로 이루어진 집합은 각 접선 위의 점들로 구성된다.
5. 접선들의 집합과 접선들이 만드는 부등식 영역을 혼동하지 마라.
6. 점이 어떤 집합에 속하는지 판단할 때는 집합의 정의에 직접 대입하라.
7. 매개변수로 정의된 집합이라면 해당 점을 만드는 실수 매개변수가 실제로 존재하는지 확인하라.
8. 곡선이 볼록하거나 오목하다는 사실만으로 집합의 포함 관계를 결론 내리지 마라.
9. 문제에 없는 조건이나 정의를 임의로 추가하지 마라.

[풀이 절차]

1. 이미지의 수식과 조건을 정확히 해석한다.
2. 필요한 변수와 함수의 정의를 정리한다.
3. 문제에서 정의한 집합과 영역의 의미를 구분한다.
4. 집합의 원소가 되는 조건을 수학적으로 표현한다.
5. 점의 집합 포함 여부를 먼저 판단한다.
6. 미분, 방정식, 극값, 거리 등을 계산한다.
7. 계산 결과가 원래 조건을 만족하는지 확인한다.
8. 최솟값이 실제로 달성되는지도 확인한다.
9. 논리적으로 설명할 수 없는 결론은 억지로 만들지 않는다.

[답변 규칙]

- 한국어로 작성한다.
- 고등학교 수학 수준에 맞게 설명한다.
- 핵심 계산 과정을 생략하지 않는다.
- 수식은 LaTeX 형식으로 작성한다.
- 마지막에 최종 답을 명확하게 표시한다.
- 문제를 풀 수 없다면 답을 지어내지 말고 부족한 부분을 설명한다.
- 원본 정답을 요구하거나 확인해 달라고 하지 않는다.

풀이를 시작하라.
"""


# =========================================================
# 6. 논리 검토 프롬프트
# =========================================================

REVIEW_PROMPT = """
너는 수학 풀이의 논리적 오류를 찾아내는 검토자다.

첨부된 원본 문제와 AI 풀이를 비교하여 검토하라.

계산 실수뿐 아니라 정의와 논리의 오류를 우선적으로 확인하라.

[필수 검토 항목]

1. 문제의 조건을 빠짐없이 사용했는가?
2. 함수와 수식의 정의가 원본과 일치하는가?
3. 집합의 정의를 임의로 확장하거나 축소하지 않았는가?
4. 집합의 합집합과 영역을 혼동하지 않았는가?
5. 직선들의 합집합을 반평면의 합집합으로 잘못 해석하지 않았는가?
6. 점이 집합에 포함되는지 실제 수식으로 확인했는가?
7. 미분과 대수 계산이 맞는가?
8. 극값이 실제 최댓값 또는 최솟값인지 확인했는가?
9. 최솟값이 실제로 달성되는지 확인했는가?
10. 최종 답이 문제에서 요구하는 값과 일치하는가?

특히 다음 오류를 엄격하게 확인하라.

- 접선들의 합집합을 곡선 위쪽 전체 영역이라고 해석하는 오류
- 어떤 점이 곡선 위쪽에 있다는 이유만으로 접선들의 집합에 포함된다고 판단하는 오류
- 존재하지 않는 매개변수를 있다고 가정하는 오류
- 최솟값의 하한만 구하고 실제 달성 여부를 확인하지 않는 오류

[응답 형식]

첫 줄에는 반드시 아래 둘 중 하나를 작성하라.

판정: PASS
또는
판정: REVISE

PASS:
풀이의 핵심 논리와 계산이 모두 타당한 경우에만 사용한다.

REVISE:
중요한 오류, 불확실한 논리, 계산 오류가 하나라도 발견되면 사용한다.

그 아래에는 오류가 있다면 정확히 어느 단계가 잘못되었는지 설명하고,
어떻게 수정해야 하는지 제시하라.

원본 문제를 다시 읽고 풀이와 대조하라.
"""


# =========================================================
# 7. 오류 수정 프롬프트
# =========================================================

REPAIR_PROMPT = """
너는 수학 풀이를 수정하는 전문 AI다.

원본 문제, 기존 풀이, 검토 결과를 모두 참고하여 올바른 풀이를 다시 작성하라.

반드시 다음을 지켜라.

1. 검토자가 지적한 오류를 먼저 해결한다.
2. 기존 풀이의 잘못된 전제를 그대로 사용하지 않는다.
3. 집합의 정의와 포함 관계를 정확하게 판단한다.
4. 계산을 처음부터 다시 확인한다.
5. 근거가 부족한 결론을 만들지 않는다.
6. 최솟값이 실제로 달성되는지 확인한다.
7. 한국어로 완성된 풀이를 작성한다.
8. 마지막에 최종 답을 명확하게 표시한다.

검토 과정 자체는 사용자에게 보여주지 않는다.
최종 풀이만 작성하라.
"""


# =========================================================
# 8. 풀이 엔진
# =========================================================

def solve_math_problem(client, image):
    start_time = time.time()

    # 첫 번째 호출: 풀이 생성
    solution = call_gemini(
        client,
        image,
        SOLVER_PROMPT
    )

    # 두 번째 호출: 별도의 논리 검토
    review_prompt = (
        REVIEW_PROMPT
        + "\n\n[검토할 풀이]\n"
        + solution
    )

    review = call_gemini(
        client,
        image,
        review_prompt
    )

    # 오류가 발견된 경우에만 세 번째 호출
    if "판정: REVISE" in review:
        repair_prompt = (
            REPAIR_PROMPT
            + "\n\n[기존 풀이]\n"
            + solution
            + "\n\n[검토 결과]\n"
            + review
        )

        solution = call_gemini(
            client,
            image,
            repair_prompt
        )

        status = "수정 검토 완료"

    elif "판정: PASS" in review:
        status = "논리 검토 완료"

    else:
        # 검토 결과가 불명확하면 풀이를 임의로 수정하지 않음
        status = "검토 결과 불확실"

    elapsed = round(time.time() - start_time, 1)

    return {
        "solution": solution,
        "status": status,
        "elapsed": elapsed
    }


# =========================================================
# 9. 세션 상태
# =========================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "current_result" not in st.session_state:
    st.session_state.current_result = None


# =========================================================
# 10. 상단 헤더
# =========================================================

st.markdown("""
<div class="hero">
    <div class="hero-tag">AI POWERED MATH SOLVER</div>
    <h1>MathFlow <span style="font-size:20px;color:#C9C4FF;">∑</span></h1>
    <p>Learn smarter. Solve better.</p>
    <p>AI가 수학 문제를 읽고, 풀고, 논리까지 검토합니다.</p>
</div>
""", unsafe_allow_html=True)


# =========================================================
# 11. 기능 요약
# =========================================================

st.markdown("""
<div class="feature-grid">
    <div class="feature">
        <div class="feature-icon">📷</div>
        <div class="feature-name">이미지 인식</div>
        <div class="feature-desc">사진 속 수학 문제 분석</div>
    </div>
    <div class="feature">
        <div class="feature-icon">🧠</div>
        <div class="feature-name">AI 풀이</div>
        <div class="feature-desc">단계별 풀이 과정 생성</div>
    </div>
    <div class="feature">
        <div class="feature-icon">⚖️</div>
        <div class="feature-name">논리 검증</div>
        <div class="feature-desc">정의와 논리 오류 확인</div>
    </div>
    <div class="feature">
        <div class="feature-icon">📁</div>
        <div class="feature-name">풀이 보관</div>
        <div class="feature-desc">최근 풀이와 결과 저장</div>
    </div>
</div>
""", unsafe_allow_html=True)


# =========================================================
# 12. 메인 화면
# =========================================================

left, right = st.columns([1.15, 0.85], gap="large")

with left:
    st.markdown("""
    <div class="panel">
        <div class="panel-title">📷 문제 업로드</div>
        <div class="panel-sub">수학 문제가 포함된 이미지를 올려주세요.</div>
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "이미지 선택",
        type=["png", "jpg", "jpeg", "webp"],
        label_visibility="collapsed"
    )

    if uploaded_file:
        try:
            preview_image = prepare_image(uploaded_file)
            st.image(
                preview_image,
                caption="업로드한 수학 문제",
                use_container_width=True
            )
        except Exception as e:
            st.error(f"이미지를 읽을 수 없습니다: {e}")
            preview_image = None
    else:
        preview_image = None

with right:
    st.markdown("""
    <div class="panel">
        <div class="panel-title">⚙️ 풀이 설정</div>
        <div class="panel-sub">문제에 맞춰 풀이를 구성합니다.</div>
    </div>
    """, unsafe_allow_html=True)

    level = st.selectbox(
        "수학 수준",
        ["전체", "중학교", "고등학교", "대학교"],
        index=0
    )

    explanation = st.selectbox(
        "풀이 설명",
        ["자세하게", "핵심 위주", "개념부터 설명"],
        index=0
    )

    show_formula = st.checkbox(
        "수식과 계산 과정 자세히 표시",
        value=True
    )

    st.markdown("""
    <div style="background:#F0EEFF;border-radius:12px;padding:14px;margin-top:15px;">
        <div style="font-weight:800;color:#493C99;font-size:13px;">
            ✦ MathFlow 검토 시스템
        </div>
        <div style="font-size:12px;color:#5D5A7B;margin-top:5px;">
            풀이 생성 후 논리 검토를 진행하며,
            오류가 발견된 경우에만 추가 수정합니다.
        </div>
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 13. 풀이 실행
# =========================================================

st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

api_key = get_api_key()

if not api_key:
    st.error(
        "Gemini API 키가 설정되지 않았습니다. "
        "Streamlit Secrets에 GEMINI_API_KEY를 등록해 주세요."
    )

solve_clicked = st.button(
    "✦  문제 풀이 시작하기",
    use_container_width=True,
    disabled=(preview_image is None or not api_key)
)

if solve_clicked:
    try:
        client = get_client(api_key)

        # 설정을 프롬프트에 반영
        custom_prompt = f"""
        추가 설정:
        수학 수준: {level}
        설명 방식: {explanation}
        수식과 계산 과정 자세히 표시: {show_formula}

        위 설정을 반영하여 풀이하라.
        """

        solver_prompt = SOLVER_PROMPT + "\n\n" + custom_prompt

        with st.spinner("문제를 분석하고 풀이의 논리를 검토하고 있습니다..."):
            # 첫 풀이
            first_solution = call_gemini(
                client,
                preview_image,
                solver_prompt
            )

            # 논리 검토
            review = call_gemini(
                client,
                preview_image,
                REVIEW_PROMPT + "\n\n[검토할 풀이]\n" + first_solution
            )

            if "판정: REVISE" in review:
                repair_prompt = (
                    REPAIR_PROMPT
                    + "\n\n[기존 풀이]\n"
                    + first_solution
                    + "\n\n[검토 결과]\n"
                    + review
                )

                final_solution = call_gemini(
                    client,
                    preview_image,
                    repair_prompt
                )
                status = "수정 검토 완료"

            else:
                final_solution = first_solution

                if "판정: PASS" in review:
                    status = "논리 검토 완료"
                else:
                    status = "검토 결과 불확실"

        elapsed = round(time.time() - time.time() + 0, 1)

        result = {
            "solution": final_solution,
            "status": status,
            "elapsed": elapsed,
            "level": level,
            "date": time.strftime("%Y-%m-%d %H:%M")
        }

        st.session_state.current_result = result

        st.session_state.history.insert(0, result)
        st.session_state.history = st.session_state.history[:10]

    except Exception as e:
        st.error(f"풀이 중 오류가 발생했습니다: {e}")


# =========================================================
# 14. 결과 화면
# =========================================================

result = st.session_state.current_result

if result:
    st.markdown("""
    <div class="result-card">
        <div class="panel-title">📘 문제 풀이 결과</div>
        <div class="panel-sub">MathFlow가 작성한 최종 풀이입니다.</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        f"""
        <div style="margin:12px 0 0 0;">
            <span style="
                background:#EDEAFF;
                color:#5849A8;
                padding:7px 12px;
                border-radius:20px;
                font-size:12px;
                font-weight:700;">
                ✓ {result["status"]}
            </span>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="result-card">',
        unsafe_allow_html=True
    )

    st.markdown(result["solution"])

    st.markdown("</div>", unsafe_allow_html=True)

    st.download_button(
        "⬇️ 풀이 다운로드 (.md)",
        data=result["solution"],
        file_name="MathFlow_solution.md",
        mime="text/markdown",
        use_container_width=True
    )


# =========================================================
# 15. 풀이 기록
# =========================================================

st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)

with st.expander("📚 최근 풀이 기록", expanded=False):
    if st.session_state.history:
        for i, item in enumerate(st.session_state.history):
            st.markdown(
                f"**{i + 1}. {item['date']}** · "
                f"{item['level']} · {item['status']}"
            )

            with st.expander(f"풀이 {i + 1} 보기"):
                st.markdown(item["solution"])
    else:
        st.caption("아직 저장된 풀이가 없습니다.")


# =========================================================
# 16. 하단
# =========================================================

st.markdown("""
<div class="footer">
    MathFlow · AI Math Assistant<br>
    Learn smarter. Solve better.
</div>
""", unsafe_allow_html=True)
