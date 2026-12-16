
import os
import time
from datetime import datetime
from io import BytesIO

import streamlit as st
from PIL import Image, ImageOps
from google import genai


# =========================================================
# 1. APP CONFIG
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
# 2. DESIGN
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Noto+Sans+KR:wght@400;500;600;700;800&display=swap');

:root {
    --primary: #6657D9;
    --primary-dark: #4538A8;
    --text: #20243A;
    --muted: #778097;
    --line: #E9EAF2;
    --surface: #FFFFFF;
    --background: #F5F6FA;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', 'Noto Sans KR', sans-serif;
    color: var(--text);
}

.stApp {
    background: var(--background);
}

.block-container {
    max-width: 1240px;
    padding-top: 1.7rem;
    padding-bottom: 3rem;
}

.hero {
    background: linear-gradient(120deg, #171B3B 0%, #383879 58%, #7160D1 100%);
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
    letter-spacing: -1.5px;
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
    border: 1px solid var(--line);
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
    color: #81889B;
    font-size: 11px;
    margin-top: 4px;
}

.section-heading {
    color: #242941;
    font-size: 18px;
    font-weight: 800;
    margin: 12px 0;
}

.panel {
    background: white;
    border: 1px solid var(--line);
    border-radius: 18px;
    padding: 21px;
    margin-bottom: 16px;
    box-shadow: 0 3px 12px rgba(30, 35, 70, .025);
}

.panel-title {
    color: #252A43;
    font-size: 16px;
    font-weight: 800;
}

.panel-caption {
    color: #81889B;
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
    min-height: 48px;
    font-weight: 800;
    transition: .2s;
}

div.stButton > button:hover {
    color: white;
    background: linear-gradient(110deg, #45399F, #6554C4);
    transform: translateY(-1px);
    border: none;
}

.stDownloadButton button {
    border-radius: 11px !important;
    min-height: 43px !important;
    font-weight: 700 !important;
}

.result-panel {
    background: white;
    border: 1px solid var(--line);
    border-radius: 18px;
    padding: 25px;
    margin-top: 18px;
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

.status-chip {
    display: inline-block;
    padding: 6px 11px;
    border-radius: 30px;
    background: #F0EDFF;
    color: #5748B0;
    font-size: 11px;
    font-weight: 800;
}

div[data-testid="stAlert"] {
    border-radius: 12px;
}

.stMarkdown, .stMarkdown p, .stMarkdown li {
    color: #252C43;
}

.footer {
    text-align: center;
    color: #9AA0B0;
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


# =========================================================
# 3. API KEY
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


# =========================================================
# 4. IMAGE PROCESSING
# =========================================================

def load_problem_image(uploaded_file):
    image = Image.open(uploaded_file)
    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")

    max_size = 1800

    if max(image.size) > max_size:
        image.thumbnail((max_size, max_size))

    return image


# =========================================================
# 5. GEMINI CALL
# =========================================================

def ask_gemini(client, image, prompt):
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=[image, prompt]
    )

    answer = getattr(response, "text", None)

    if not answer or not answer.strip():
        raise RuntimeError("AI가 답변을 생성하지 못했습니다.")

    return answer.strip()


# =========================================================
# 6. SOLVER PROMPT
# =========================================================

SOLVER_PROMPT = """
너는 수학 문제를 정확하게 해결하는 전문 수학 AI다.

첨부된 사진의 문제를 직접 읽고 해결하라.

━━━━━━━━━━━━━━━━━━━━━━━━
[1. 문제 해석]
━━━━━━━━━━━━━━━━━━━━━━━━

- 문제의 모든 조건과 수식을 확인한다.
- 함수, 변수, 구간, 집합의 정의를 정확히 구분한다.
- 문제에서 요구하는 값이 무엇인지 확인한다.
- 문제에 없는 조건을 임의로 추가하지 않는다.
- 이미지가 불명확하면 추측으로 수식을 만들지 않는다.

━━━━━━━━━━━━━━━━━━━━━━━━
[2. 수학적 정의와 논리]
━━━━━━━━━━━━━━━━━━━━━━━━

이 단계는 계산보다 먼저 수행한다.

특히 다음을 엄격하게 지킨다.

1. 집합의 정의와 영역의 정의를 구분한다.

2. 직선들의 합집합은 각각의 직선 위에 있는 점들의 집합이다.
   직선 위쪽 또는 아래쪽 반평면 전체가 아니다.

3. 곡선의 모든 접선으로 이루어진 집합은
   각 접선 위의 점들로 구성된다.

4. 접선들의 합집합과 접선들이 둘러싸는 영역을
   절대로 혼동하지 않는다.

5. 곡선이 볼록하거나 오목하다는 이유만으로
   접선들의 합집합이 특정 영역 전체라고 판단하지 않는다.

6. 점이 집합에 포함되는지 판단할 때는
   집합의 정의에 직접 대입한다.

7. 매개변수로 정의된 집합이라면
   해당 점을 만드는 실수 매개변수가 존재하는지 확인한다.

8. 포함 관계를 확인하기 전에 거리의 최솟값을
   0이라고 결론 내리지 않는다.

9. 최솟값의 하한만 구하지 말고 실제로 달성되는지 확인한다.

━━━━━━━━━━━━━━━━━━━━━━━━
[3. 풀이]
━━━━━━━━━━━━━━━━━━━━━━━━

- 문제에 적합한 풀이 방법을 선택한다.
- 미분, 적분, 방정식, 부등식 등을 정확히 사용한다.
- 중요한 계산 과정을 생략하지 않는다.
- 극값을 구할 때 정의역과 경계도 확인한다.
- 필요하면 다른 방법으로 결과를 확인한다.
- 최종 답이 원래 조건을 만족하는지 대입한다.

━━━━━━━━━━━━━━━━━━━━━━━━
[4. 답변]
━━━━━━━━━━━━━━━━━━━━━━━━

- 한국어로 작성한다.
- 고등학교 수학 수준에 맞춰 설명한다.
- 수식은 LaTeX 형식으로 작성한다.
- 풀이 과정은 읽기 쉽게 구분한다.
- 마지막에 최종 답을 표시한다.
- 풀 수 없거나 조건이 불명확하면 억지로 답을 만들지 않는다.
- 원본 정답을 요구하거나 확인해 달라고 하지 않는다.

이제 문제를 풀어라.
"""


# =========================================================
# 7. INDEPENDENT REVIEW PROMPT
# =========================================================

REVIEW_PROMPT = """
너는 첫 번째 풀이를 무조건 믿지 않는 독립적인 수학 검토자다.

원본 문제 이미지와 풀이를 비교해서 오류를 찾아라.

중요:
기존 풀이의 결론을 정당화하려 하지 마라.
처음부터 원본 문제의 조건과 정의를 확인하고 검토하라.

[검토 순서]

1. 원본 문제의 수식과 조건을 다시 읽는다.
2. 문제에서 정의한 집합과 함수의 의미를 확인한다.
3. 풀이가 집합의 정의를 임의로 바꾸지 않았는지 확인한다.
4. 합집합과 영역을 혼동하지 않았는지 확인한다.
5. 점의 집합 포함 여부를 수학적으로 확인했는지 확인한다.
6. 미분과 계산이 정확한지 확인한다.
7. 극값의 조건과 정의역을 확인한다.
8. 최솟값이 실제로 달성되는지 확인한다.
9. 최종 답이 문제에서 요구한 값인지 확인한다.

[특별 주의]

예를 들어 접선들의 합집합이 문제에 주어졌다면
접선 위의 점들만 집합에 속한다.

접선들이 곡선 위쪽에 있다는 이유만으로
곡선 위쪽 전체가 집합이라고 결론 내리면 안 된다.

점이 집합에 속하는지는
실제 매개변수 또는 집합의 정의를 이용해 판단해야 한다.

[출력 형식]

반드시 첫 줄에 다음 중 하나를 작성한다.

판정: PASS
판정: REVISE
판정: UNCERTAIN

PASS:
핵심 논리와 계산에 구체적인 오류가 발견되지 않았을 때만 사용한다.

REVISE:
논리 오류 또는 계산 오류가 확인되었을 때 사용한다.

UNCERTAIN:
원본 이미지 판독이 불명확하거나 검증할 근거가 부족할 때 사용한다.

이후 다음을 작성한다.

- 발견한 오류
- 오류가 발생한 단계
- 올바른 접근 방법
- 수정이 필요한 부분

검토 결과를 무조건 PASS로 만들지 마라.
"""


# =========================================================
# 8. REPAIR PROMPT
# =========================================================

REPAIR_PROMPT = """
너는 수학 풀이를 수정하는 전문 수학 AI다.

원본 문제 이미지, 기존 풀이, 독립 검토 결과를 참고하여
문제를 처음부터 다시 해결하라.

[수정 원칙]

1. 잘못된 전제를 그대로 사용하지 않는다.
2. 원본 문제의 정의를 먼저 확인한다.
3. 집합과 영역의 의미를 정확히 구분한다.
4. 점의 포함 여부를 실제 수식으로 확인한다.
5. 계산을 다시 수행한다.
6. 최솟값이 실제로 달성되는지 확인한다.
7. 검토자가 지적한 오류를 반드시 해결한다.
8. 근거가 없는 답을 만들지 않는다.

[출력]

- 완성된 한국어 풀이만 출력한다.
- 검토 과정은 사용자에게 보여주지 않는다.
- 마지막에 최종 답을 명확히 표시한다.
"""


# =========================================================
# 9. SOLUTION ENGINE
# =========================================================

def solve_problem(client, image, level, explanation):
    start_time = time.perf_counter()

    settings = f"""
    추가 설정:
    수학 수준: {level}
    설명 방식: {explanation}

    위 설정을 반영하여 풀이하라.
    """

    # 1차: 풀이
    first_solution = ask_gemini(
        client,
        image,
        SOLVER_PROMPT + "\n\n" + settings
    )

    # 2차: 별도 검토
    review = ask_gemini(
        client,
        image,
        REVIEW_PROMPT
        + "\n\n[검토할 풀이]\n"
        + first_solution
    )

    # 판정 추출
    first_line = review.splitlines()[0].strip().upper()

    if "REVISE" in first_line:
        # 오류가 확인된 경우에만 수정
        repair_prompt = (
            REPAIR_PROMPT
            + "\n\n[기존 풀이]\n"
            + first_solution
            + "\n\n[검토 결과]\n"
            + review
        )

        final_solution = ask_gemini(
            client,
            image,
            repair_prompt
        )

        status = "오류 수정 후 풀이 생성"
        confidence = "수정 완료 · 재검증 필요"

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
        "review": review,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M")
    }


# =========================================================
# 10. SESSION STATE
# =========================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "result" not in st.session_state:
    st.session_state.result = None

if "last_upload_name" not in st.session_state:
    st.session_state.last_upload_name = None


# =========================================================
# 11. HEADER
# =========================================================

st.markdown("""
<div class="hero">
    <div class="hero-label">AI POWERED MATH ASSISTANT</div>
    <h1>MathFlow ∑</h1>
    <p>Learn smarter. Solve better.</p>
    <p>AI가 수학 문제를 분석하고, 풀고, 논리적 오류를 검토합니다.</p>
</div>
""", unsafe_allow_html=True)


# =========================================================
# 12. FEATURE DASHBOARD
# =========================================================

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
        <div class="feature-desc">정의와 포함 관계 확인</div>
    </div>
    <div class="feature-card">
        <div class="feature-icon">📥</div>
        <div class="feature-title">풀이 저장</div>
        <div class="feature-desc">풀이 다운로드 및 기록</div>
    </div>
</div>
""", unsafe_allow_html=True)


# =========================================================
# 13. MAIN INPUT AREA
# =========================================================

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

    problem_image = None

    if uploaded_file:
        try:
            problem_image = load_problem_image(uploaded_file)

            st.image(
                problem_image,
                caption="업로드된 문제",
                use_container_width=True
            )

            if st.session_state.last_upload_name != uploaded_file.name:
                st.session_state.result = None
                st.session_state.last_upload_name = uploaded_file.name

        except Exception as e:
            st.error(f"이미지를 불러오지 못했습니다: {e}")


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
            ✦ 논리 검토 시스템
        </div>
        <div style="font-size:12px;color:#625D85;margin-top:6px;">
            풀이 생성 후 별도 검토를 진행합니다.
            오류가 발견된 경우에만 추가 수정을 진행합니다.
        </div>
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 14. SOLVE BUTTON
# =========================================================

api_key = get_api_key()

if not api_key:
    st.error(
        "Gemini API 키가 설정되지 않았습니다. "
        ".streamlit/secrets.toml 파일을 확인하세요."
    )

st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

solve_clicked = st.button(
    "✦  문제 풀이 시작하기",
    use_container_width=True,
    disabled=(problem_image is None or not api_key)
)


if solve_clicked:
    try:
        client = get_client(api_key)

        with st.spinner(
            "문제를 분석하고 풀이의 논리를 검토하고 있습니다..."
        ):
            result = solve_problem(
                client,
                problem_image,
                level,
                explanation
            )

        st.session_state.result = result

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


# =========================================================
# 15. RESULT
# =========================================================

result = st.session_state.result

if result:
    st.markdown("""
    <div class="result-panel">
        <div class="panel-title">📘 풀이 결과</div>
        <div class="panel-caption">
            문제 풀이와 별도 검토 결과를 바탕으로 생성한 답변입니다.
        </div>
    """, unsafe_allow_html=True)

    st.markdown(
        f'<span class="status-chip">{result["status"]}</span>',
        unsafe_allow_html=True
    )

    st.markdown(
        f'<span class="status-chip">{result["confidence"]}</span>',
        unsafe_allow_html=True
    )

    st.markdown(
        f'<span class="status-chip">⏱ {result["elapsed"]}초</span>',
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.markdown(result["solution"])

    st.markdown("</div>", unsafe_allow_html=True)

    st.download_button(
        label="⬇️ 풀이 다운로드",
        data=result["solution"],
        file_name="MathFlow_solution.md",
        mime="text/markdown",
        use_container_width=True
    )


# =========================================================
# 16. HISTORY
# =========================================================

st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)

with st.expander("📚 최근 풀이 기록", expanded=False):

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


# =========================================================
# 17. FOOTER
# =========================================================

st.markdown("""
<div class="footer">
    MathFlow · AI Math Assistant<br>
    Learn smarter. Solve better.
</div>
""", unsafe_allow_html=True)
