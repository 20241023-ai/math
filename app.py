
import streamlit as st
from google import genai
from google.genai import types
from PIL import Image
from io import BytesIO
import sympy as sp
import re
import json
import hashlib

# =========================================
# 1. 기본 설정
# =========================================

st.set_page_config(
    page_title="MathFlow | AI Math Assistant",
    page_icon="📐",
    layout="wide",
    initial_sidebar_state="collapsed"
)

MODEL_NAME = "gemini-3.1-flash-lite"

# =========================================
# 2. 디자인
# =========================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Noto+Sans+KR:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', 'Noto Sans KR', sans-serif;
}

.stApp {
    background: #f5f6fc;
    color: #20233a;
}

.block-container {
    max-width: 1050px;
    padding-top: 2rem;
    padding-bottom: 4rem;
}

.hero {
    background: linear-gradient(
        120deg,
        #171b3b 0%,
        #38317d 55%,
        #7554c9 100%
    );
    padding: 42px 38px;
    border-radius: 24px;
    color: white;
    margin-bottom: 28px;
    box-shadow: 0 12px 35px rgba(42, 35, 105, 0.16);
}

.hero-label {
    color: #d8d1ff;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 2px;
}

.hero h1 {
    color: white !important;
    font-size: 42px !important;
    font-weight: 800 !important;
    margin: 10px 0 8px 0 !important;
}

.hero p {
    color: #e7e4ff !important;
    font-size: 16px;
    margin-bottom: 0;
}

.section-card {
    background: white;
    border: 1px solid #e9e9f3;
    border-radius: 20px;
    padding: 25px;
    margin-bottom: 20px;
    box-shadow: 0 5px 20px rgba(35, 35, 80, 0.035);
}

.section-title {
    color: #25264a;
    font-size: 20px;
    font-weight: 800;
    margin-bottom: 8px;
}

.section-desc {
    color: #777b91;
    font-size: 14px;
    margin-bottom: 18px;
}

.result-card {
    background: white;
    border: 1px solid #e8e7f4;
    border-radius: 20px;
    padding: 30px;
    box-shadow: 0 7px 25px rgba(35, 35, 80, 0.045);
    margin-bottom: 18px;
}

div.stButton > button {
    background: linear-gradient(100deg, #6654d9, #8870e8);
    color: white;
    border: none;
    border-radius: 12px;
    min-height: 48px;
    font-weight: 700;
    transition: 0.2s;
}

div.stButton > button:hover {
    background: linear-gradient(100deg, #5141c2, #725bd5);
    color: white;
    border: none;
    transform: translateY(-1px);
}

div[data-testid="stFileUploader"] {
    background: #fafaff;
    border: 1.5px dashed #c9c4ed;
    border-radius: 15px;
    padding: 15px;
}

h1, h2, h3, h4 {
    color: #25264a !important;
}

p, li, label, .stMarkdown {
    color: #33364d;
}

hr {
    border-color: #e9e9f3;
}

.footer {
    text-align: center;
    color: #9698aa;
    font-size: 12px;
    padding: 25px 0 5px 0;
}

@media (max-width: 700px) {
    .hero {
        padding: 30px 23px;
    }

    .hero h1 {
        font-size: 32px !important;
    }

    .section-card, .result-card {
        padding: 20px;
    }
}
</style>
""", unsafe_allow_html=True)


# =========================================
# 3. API 연결
# =========================================

try:
    api_key = st.secrets["GEMINI_API_KEY"]

except Exception:
    st.error(
        "Gemini API 키를 찾을 수 없습니다. "
        ".streamlit/secrets.toml 파일을 확인해 주세요."
    )
    st.stop()


@st.cache_resource
def get_client(key):
    return genai.Client(api_key=key)


client = get_client(api_key)


# =========================================
# 4. 세션 상태
# =========================================

defaults = {
    "solution": "",
    "history": [],
    "uploaded_hash": None,
    "last_filename": None,
    "last_error": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =========================================
# 5. 이미지 처리
# =========================================

def load_image(uploaded_file):
    image = Image.open(
        BytesIO(uploaded_file.getvalue())
    )

    image.load()

    if image.mode != "RGB":
        image = image.convert("RGB")

    return image


def get_image_hash(uploaded_file):
    return hashlib.sha256(
        uploaded_file.getvalue()
    ).hexdigest()


# =========================================
# 6. Gemini 호출
# =========================================

def ask_gemini(contents, temperature=0.2):

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=contents,
        config=types.GenerateContentConfig(
            temperature=temperature
        )
    )

    result = response.text

    if not result or not result.strip():
        raise ValueError(
            "AI가 빈 답변을 반환했습니다."
        )

    return result.strip()


# =========================================
# 7. 최초 풀이 생성
# =========================================

def create_solution(image):

    prompt = """
너는 수학 교육 전문가이자 정확한 풀이를 제공하는 선생님이다.

첨부된 수학 문제 이미지를 직접 읽고 해결하라.

[중요한 규칙]

1. 이미지에 실제로 적힌 문제만 풀어라.
2. 숫자, 부호, 지수, 분수, 루트, 괄호를 주의 깊게 읽어라.
3. 이미지가 흐리거나 문제를 판독할 수 없다면 임의로 추측하지 말고 알려라.
4. 문제의 조건을 정확하게 파악하라.
5. 계산을 생략하지 말고 필요한 과정을 순서대로 설명하라.
6. 사용하지 않은 조건이나 근거 없는 가정을 추가하지 마라.
7. 답을 구한 뒤 원래 조건에 대입하거나 다른 방법으로 확인하라.
8. 불확실한 경우 정답이라고 단정하지 마라.

[출력 형식]

## 문제 풀이

문제를 해결하는 핵심 아이디어를 짧게 설명한다.

## 풀이 과정

수식과 설명을 단계별로 정리한다.
각 단계는 이해하기 쉬운 문장으로 설명한다.

## 최종 답

정답을 명확하게 표시한다.

[작성 스타일]

- 학생이 읽기 편한 친절한 설명
- 한 문단이 너무 길지 않게 작성
- 수식은 LaTeX 형식 사용
- 내부 검증 과정은 공개하지 않는다.
- 답만 제시하지 말고 이해할 수 있는 풀이를 제공한다.
"""

    return ask_gemini(
        [image, prompt],
        temperature=0.2
    )


# =========================================
# 8. 독립적인 다른 풀이 생성
# =========================================

def create_independent_solution(image, approach):

    prompt = f"""
너는 독립적으로 수학 문제를 해결하는 전문가다.

첨부된 원본 문제를 다시 분석하고
기존 풀이를 참고하지 말고 독립적으로 풀어라.

이번 풀이의 접근 방향:

{approach}

[필수 규칙]

1. 원본 이미지의 문제를 직접 읽는다.
2. 기존 풀이의 정답이나 계산을 그대로 따라 하지 않는다.
3. 가능한 한 기존 풀이와 다른 방법을 선택한다.
4. 다른 방법이 적절하지 않다면 가장 타당한 방법으로 정확히 푼다.
5. 계산과 논리를 단계별로 확인한다.
6. 원래 문제의 조건에 답을 대입하여 확인한다.
7. 문제를 정확히 읽을 수 없다면 추측하지 않는다.

[출력 형식]

## 문제 풀이

## 풀이 과정

## 최종 답

내부 검산 기록이나 사고 과정을 공개하지 말고
완성된 수학 풀이만 작성하라.
"""

    return ask_gemini(
        [image, prompt],
        temperature=0.2
    )


# =========================================
# 9. SymPy 숫자 계산 검증
# =========================================

def check_numeric_equalities(text):

    errors = []

    for line_number, line in enumerate(
        text.splitlines(),
        start=1
    ):

        if "=" not in line:
            continue

        # LaTeX나 문자식은 단순 숫자 검사에서 제외
        cleaned = line.replace("=", "")

        if re.search(
            r"[a-zA-Z가-힣\\$]",
            cleaned
        ):
            continue

        parts = line.split("=")

        if len(parts) != 2:
            continue

        left = parts[0].strip()
        right = parts[1].strip()

        allowed = re.compile(
            r"^[0-9+\-*/().\s^]+$"
        )

        if not allowed.match(left):
            continue

        if not allowed.match(right):
            continue

        try:
            left_expr = sp.sympify(
                left.replace("^", "**")
            )

            right_expr = sp.sympify(
                right.replace("^", "**")
            )

            difference = sp.simplify(
                left_expr - right_expr
            )

            if difference != 0:
                errors.append({
                    "line": line_number,
                    "expression": line.strip()
                })

        except Exception:
            continue

    return errors


# =========================================
# 10. Gemini 독립 검증
# =========================================

def verify_solution(image, solution):

    prompt = f"""
너는 수학 풀이를 검토하는 엄격한 검수자다.

첨부된 원본 문제 이미지와 AI가 작성한 풀이를 비교해라.

[검토할 풀이]

{solution}

[검토 기준]

1. 원본 이미지의 문제를 정확히 읽었는가?
2. 문제의 조건을 빠짐없이 사용했는가?
3. 사용한 공식이 적절한가?
4. 계산 과정에 오류가 있는가?
5. 논리적으로 비약한 부분이 있는가?
6. 최종 답이 원래 문제의 조건을 만족하는가?
7. 풀이 과정과 최종 답이 서로 일치하는가?

[중요]

- 원본 문제와 풀이를 직접 비교하라.
- 풀이가 그럴듯하다는 이유만으로 통과시키지 마라.
- 오류가 있다면 정확히 어떤 부분이 틀렸는지 찾아라.
- 원본 이미지가 판독되지 않는 경우에는 억지로 통과시키지 마라.

다음 JSON 형식으로만 답하라.

{{
  "correct": true 또는 false,
  "reason": "오류가 있다면 구체적으로 설명",
  "corrections": "수정해야 할 내용"
}}
"""

    raw = ask_gemini(
        [image, prompt],
        temperature=0.1
    )

    match = re.search(
        r"\{.*\}",
        raw,
        re.DOTALL
    )

    if not match:
        return {
            "correct": False,
            "reason": "검증 결과를 읽지 못했습니다.",
            "corrections": "풀이를 다시 확인해 주세요."
        }

    try:
        data = json.loads(match.group())

        if not isinstance(data, dict):
            raise ValueError("잘못된 검증 형식")

        return data

    except Exception:
        return {
            "correct": False,
            "reason": "검증 결과 형식이 올바르지 않습니다.",
            "corrections": "풀이를 다시 생성합니다."
        }


# =========================================
# 11. 오류 수정
# =========================================

def improve_solution(
    image,
    original_solution,
    verification,
    numeric_errors
):

    prompt = f"""
너는 수학 문제의 오답을 수정하는 전문가다.

아래 풀이에서 발견된 문제를 모두 수정하라.

[기존 풀이]

{original_solution}

[검증 결과]

{json.dumps(verification, ensure_ascii=False)}

[숫자 계산 검사 결과]

{json.dumps(numeric_errors, ensure_ascii=False)}

[수정 규칙]

1. 반드시 첨부된 원본 문제 이미지를 다시 확인하라.
2. 발견된 오류를 정확하게 수정하라.
3. 기존 풀이가 잘못된 경우 처음부터 다시 풀어라.
4. 계산을 직접 다시 확인하라.
5. 수정되지 않은 오류가 남지 않도록 검토하라.
6. 불확실한 부분은 추측하지 마라.
7. 내부 검증 과정은 출력하지 마라.

[출력 형식]

## 문제 풀이

## 풀이 과정

## 최종 답

학생이 읽기 쉽고 깔끔한 풀이만 출력하라.
"""

    return ask_gemini(
        [image, prompt],
        temperature=0.1
    )


# =========================================
# 12. 세 풀이 비교 및 최종 해설
# =========================================

def create_final_solution(
    image,
    solutions,
    checks
):

    prompt = f"""
너는 수학 문제의 최종 정답을 결정하는 검토 전문가다.

원본 문제 이미지와 서로 독립적으로 생성된 세 가지 풀이를
비교하여 가장 정확한 최종 해설을 작성하라.

[독립적인 풀이 A]

{solutions[0]}

[독립적인 풀이 B]

{solutions[1]}

[독립적인 풀이 C]

{solutions[2]}

[각 풀이의 검토 결과]

{json.dumps(checks, ensure_ascii=False)}

[최종 판단 규칙]

1. 세 풀이가 같은 답이라고 무조건 정답으로 판단하지 마라.
2. 원본 문제의 조건과 직접 비교하라.
3. 계산 과정과 수학적 논리를 다시 확인하라.
4. 잘못된 풀이가 있다면 제외하라.
5. 풀이가 서로 다르면 어떤 풀이가 원본 조건에 맞는지 판단하라.
6. 판단할 근거가 부족하다면 임의로 정답을 만들어 내지 마라.
7. 가장 타당한 풀이 하나를 선택하여 이해하기 쉽게 정리하라.
8. 검산 과정, 다른 풀이, 내부 판단 과정은 출력하지 마라.

[출력 형식]

## 문제 풀이

핵심 개념과 접근 방법을 간단히 설명한다.

## 풀이 과정

학생이 이해하기 편하도록 순서대로 설명한다.
필요한 수식과 계산 과정을 빠뜨리지 않는다.

## 최종 답

정답을 명확하게 표시한다.

검토 기록이나 다른 풀이를 공개하지 말고
최종적으로 선택한 풀이만 출력하라.
"""

    return ask_gemini(
        [image, prompt],
        temperature=0.1
    )


# =========================================
# 13. 최종 검증
# =========================================

def final_verification(image, solution):

    checks = []

    # 독립 검산 2회
    for _ in range(2):

        try:
            result = verify_solution(
                image,
                solution
            )

            checks.append(result)

        except Exception as e:

            checks.append({
                "correct": False,
                "reason": str(e),
                "corrections": "검증 실패"
            })

    return checks


# =========================================
# 14. 전체 풀이 파이프라인
# =========================================

def solve_with_verification(image):

    # 1. 최초 풀이
    original = create_solution(image)

    # 2. 다른 방법으로 독립 풀이 1
    alternative_1 = create_independent_solution(
        image,
        "기존 풀이와 다른 수학적 접근법을 사용하라. "
        "가능하다면 공식의 유도나 대수적 변형을 활용하라."
    )

    # 3. 다른 방법으로 독립 풀이 2
    alternative_2 = create_independent_solution(
        image,
        "앞선 풀이들과 독립적으로 문제를 다시 분석하라. "
        "가능하다면 대입, 역산, 다른 공식 또는 별도의 "
        "수학적 방법으로 답을 확인하라."
    )

    solutions = [
        original,
        alternative_1,
        alternative_2
    ]

    # 4. 세 풀이 각각 검증
    checks = []

    for solution in solutions:

        try:
            check = verify_solution(
                image,
                solution
            )

        except Exception as e:

            check = {
                "correct": False,
                "reason": str(e),
                "corrections": "검증을 완료하지 못했습니다."
            }

        numeric_errors = check_numeric_equalities(
            solution
        )

        checks.append({
            "correct": check.get("correct") is True,
            "reason": check.get("reason", ""),
            "corrections": check.get("corrections", ""),
            "numeric_errors": numeric_errors
        })

    # 5. 세 풀이를 종합하여 최종 풀이 생성
    final_solution = create_final_solution(
        image,
        solutions,
        checks
    )

    # 6. 최종 풀이 검산 2회
    final_checks = final_verification(
        image,
        final_solution
    )

    final_numeric = check_numeric_equalities(
        final_solution
    )

    # 7. 오류 발견 시 최종 풀이 수정
    if (
        not all(
            item.get("correct") is True
            for item in final_checks
        )
        or final_numeric
    ):

        combined_feedback = {
            "correct": False,
            "reason": "최종 독립 검토에서 확인이 필요한 부분이 발견되었습니다.",
            "corrections": json.dumps(
                final_checks,
                ensure_ascii=False
            )
        }

        final_solution = improve_solution(
            image,
            final_solution,
            combined_feedback,
            final_numeric
        )

        # 8. 수정된 풀이 다시 검산 2회
        final_checks = final_verification(
            image,
            final_solution
        )

        final_numeric = check_numeric_equalities(
            final_solution
        )

    # 9. 마지막 확인
    if (
        not all(
            item.get("correct") is True
            for item in final_checks
        )
        or final_numeric
    ):

        final_solution += """

---

**확인 안내:** 여러 방식으로 풀이를 비교했지만
일부 내용을 확실하게 검증하지 못했습니다.
원본 문제의 수식과 최종 답을 한 번 더 확인해 주세요.
"""

    return final_solution


# =========================================
# 15. 화면 구성
# =========================================

st.markdown("""
<div class="hero">
    <div class="hero-label">AI MATH ASSISTANT</div>
    <h1>MathFlow</h1>
    <p>AI가 수학 문제를 읽고, 풀고, 다시 확인합니다.</p>
</div>
""", unsafe_allow_html=True)


# =========================================
# 16. 문제 업로드
# =========================================

st.markdown("""
<div class="section-card">
    <div class="section-title">📷 수학 문제 업로드</div>
    <div class="section-desc">
        문제 사진을 올리면 AI가 여러 방법으로 풀고 비교합니다.
    </div>
</div>
""", unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "문제 사진 선택",
    type=["png", "jpg", "jpeg", "webp"],
    label_visibility="collapsed"
)


if uploaded_file is not None:

    try:

        image = load_image(uploaded_file)
        current_hash = get_image_hash(uploaded_file)

        # 새로운 이미지가 올라오면 이전 풀이 초기화
        if current_hash != st.session_state.uploaded_hash:

            st.session_state.solution = ""
            st.session_state.uploaded_hash = current_hash
            st.session_state.last_filename = uploaded_file.name

        st.image(
            image,
            caption="업로드한 수학 문제",
            use_container_width=True
        )

        st.markdown("---")

        if st.button(
            "✨ 문제 풀이 시작하기",
            use_container_width=True
        ):

            with st.spinner(
                "문제를 여러 방법으로 풀고 검토하고 있습니다. 잠시만 기다려 주세요."
            ):

                try:

                    result = solve_with_verification(
                        image
                    )

                    st.session_state.solution = result
                    st.session_state.last_error = None

                    st.session_state.history.insert(
                        0,
                        {
                            "filename": uploaded_file.name,
                            "solution": result
                        }
                    )

                    st.session_state.history = (
                        st.session_state.history[:10]
                    )

                except Exception as e:

                    st.session_state.last_error = str(e)

                    st.error(
                        "풀이 중 오류가 발생했습니다. "
                        "API 키, 모델 이름, 사용량 제한을 확인해 주세요."
                    )

                    st.exception(e)

    except Exception as e:

        st.error("이미지를 읽을 수 없습니다.")
        st.exception(e)


# =========================================
# 17. 풀이 결과
# =========================================

if st.session_state.solution:

    st.markdown("---")

    st.markdown("""
    <div class="result-card">
        <div class="section-title">📘 수학 문제 풀이</div>
        <div class="section-desc">
            핵심 개념부터 최종 답까지 차근차근 정리했습니다.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        st.session_state.solution
    )

    st.download_button(
        label="📥 풀이 다운로드",
        data=st.session_state.solution,
        file_name="MathFlow_풀이.md",
        mime="text/markdown",
        use_container_width=True
    )

    if st.button(
        "🗑️ 풀이 결과 지우기",
        use_container_width=True
    ):

        st.session_state.solution = ""
        st.rerun()


# =========================================
# 18. 최근 풀이 기록
# =========================================

if st.session_state.history:

    st.markdown("---")
    st.subheader("🕘 최근 풀이")

    for index, item in enumerate(
        st.session_state.history
    ):

        with st.expander(
            f"📄 {item['filename']}"
        ):

            st.markdown(
                item["solution"]
            )

            st.download_button(
                "이 풀이 다운로드",
                data=item["solution"],
                file_name=f"MathFlow_풀이_{index + 1}.md",
                mime="text/markdown",
                key=f"download_{index}"
            )


# =========================================
# 19. 푸터
# =========================================

st.markdown("""
<div class="footer">
    MathFlow · Learn smarter. Solve better.<br>
    AI Math Assistant
</div>
""", unsafe_allow_html=True)
