import json
import os
import streamlit as st
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

DEFAULT_MODEL = "openai/gpt-oss-120b"

st.set_page_config(page_title="AI Quiz Generator", page_icon="🧠", layout="centered")
st.title("🧠 AI Quiz Generator")
st.caption(f"Powered by Groq API (`{DEFAULT_MODEL}`)")

env_key = os.getenv("GROQ_API_KEY", "")
with st.sidebar:
    st.header("Configuration")
    api_key = st.text_input(
        "Groq API Key",
        value=env_key,
        type="password",
        help="Get a free API key from console.groq.com",
    )
    model_name = st.selectbox(
        "Model",
        options=[
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
            "llama-3.1-8b-instant",
            "llama-3.3-70b-versatile",
        ],
        index=0,
    )
    reasoning_effort = st.selectbox(
        "Reasoning Effort",
        options=["low", "medium", "high"],
        index=0,
        help="Controls how much internal reasoning the model uses before returning JSON.",
    )

if "quiz_data" not in st.session_state:
    st.session_state.quiz_data = None
if "submitted" not in st.session_state:
    st.session_state.submitted = False
if "user_answers" not in st.session_state:
    st.session_state.user_answers = {}


def generate_quiz(
    client: Groq,
    topic: str,
    num_questions: int,
    difficulty: str,
    model: str,
    effort: str,
) -> list[dict]:
    system_prompt = (
        "You are a quiz generator. Return ONLY valid JSON matching this exact schema:\n"
        '{"questions": [{"question": "string", "options": ["A", "B", "C", "D"], '
        '"answer_index": 0, "explanation": "string"}]}\n'
        "Rules:\n"
        "- Exactly 4 distinct options per question.\n"
        "- Never include, bold, label, or hint at the correct answer inside the question text or options.\n"
        "- Put the explanation ONLY inside the 'explanation' field (shown only after grading).\n"
        "- answer_index must be an integer 0-3.\n"
        "- No markdown fences or extra text."
    )
    user_prompt = (
        f"Create a {difficulty} multiple-choice quiz about '{topic}' "
        f"with {num_questions} questions. Do not reveal answers in the questions or choices."
    )

    request_kwargs = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.4,
        "response_format": {"type": "json_object"},
    }

    if model.startswith("openai/gpt-oss-"):
        request_kwargs["reasoning_effort"] = effort
        request_kwargs["reasoning_format"] = "hidden"

    response = client.chat.completions.create(**request_kwargs)

    raw_content = response.choices[0].message.content or "{}"
    parsed = json.loads(raw_content)
    questions = parsed.get("questions", [])
    if not isinstance(questions, list) or len(questions) == 0:
        raise ValueError("Model returned an empty or invalid question list.")
    return questions


col1, col2 = st.columns([2, 1])
with col1:
    topic = st.text_input("Quiz Topic", placeholder="e.g., Python Basics, World History, Photosynthesis")
with col2:
    difficulty = st.selectbox("Difficulty", ["Easy", "Medium", "Hard"], index=1)

num_questions = st.slider("Number of Questions", min_value=3, max_value=10, value=5)

if st.button("Generate Quiz", type="primary"):
    if not api_key:
        st.error("Please enter your Groq API key in the sidebar or set `GROQ_API_KEY`.")
    elif not topic.strip():
        st.warning("Please enter a quiz topic first.")
    else:
        with st.spinner(f"Generating quiz questions with {model_name}..."):
            try:
                groq_client = Groq(api_key=api_key.strip())
                st.session_state.quiz_data = generate_quiz(
                    client=groq_client,
                    topic=topic.strip(),
                    num_questions=num_questions,
                    difficulty=difficulty,
                    model=model_name,
                    effort=reasoning_effort,
                )
                st.session_state.submitted = False
                st.session_state.user_answers = {}
                for idx in range(len(st.session_state.quiz_data)):
                    st.session_state.pop(f"q_{idx}", None)
            except Exception as exc:
                st.error(f"Failed to generate quiz: {exc}")

if st.session_state.quiz_data:
    st.divider()
    current_selections = {}

    with st.form("quiz_form"):
        for idx, q in enumerate(st.session_state.quiz_data):
            st.markdown(f"**Q{idx + 1}. {q['question']}**")
            options = q["options"]
            choice = st.radio(
                label=f"Select answer for Q{idx + 1}",
                options=range(len(options)),
                index=None,
                format_func=lambda i, opts=options: opts[i],
                key=f"q_{idx}",
                label_visibility="collapsed",
            )
            current_selections[idx] = choice
            st.write("")

        submit_btn = st.form_submit_button("Submit Quiz")
        if submit_btn:
            if any(val is None for val in current_selections.values()):
                st.warning("Please select an answer for every question before submitting.")
            else:
                st.session_state.user_answers = current_selections
                st.session_state.submitted = True

    if st.session_state.submitted and st.session_state.user_answers:
        score = 0
        total = len(st.session_state.quiz_data)
        st.divider()
        st.subheader("Results & Explanations")

        for idx, q in enumerate(st.session_state.quiz_data):
            correct_idx = int(q["answer_index"])
            picked_idx = int(st.session_state.user_answers[idx])
            is_correct = picked_idx == correct_idx
            if is_correct:
                score += 1

            status = "✅ Correct" if is_correct else "❌ Incorrect"
            st.markdown(f"**Q{idx + 1}. {status}** — {q['question']}")
            st.write(f"- Your answer: `{q['options'][picked_idx]}`")
            st.write(f"- Correct answer: `{q['options'][correct_idx]}`")
            st.caption(f"Explanation: {q.get('explanation', 'No explanation provided.')}")

        st.success(f"Final Score: **{score} / {total}** ({round((score / total) * 100)}%)")
