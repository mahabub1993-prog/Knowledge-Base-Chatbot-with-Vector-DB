import streamlit as st
from src.chatbot import KapalkundalaChatbot

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="কপালকুণ্ডলা AI",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# PREMIUM CSS
# ==========================================
st.markdown("""
<style>

/* ==========================================
   GLOBAL PAGE BACKGROUND
========================================== */

html, body, .stApp {
    background: #081426 !important;
    color: #FFFFFF !important;
}

[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stMainBlockContainer"] {
    background: #081426 !important;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* ==========================================
   FIX TOP WHITE HEADER
========================================== */

[data-testid="stHeader"] {
    background: #081426 !important;
}

[data-testid="stToolbar"] {
    background: transparent !important;
}

header {
    background: #081426 !important;
}

[data-testid="stDecoration"] {
    background: #D4AF37 !important;
}

/* ==========================================
   FIX BOTTOM WHITE AREA
========================================== */

[data-testid="stBottom"] {
    background: #081426 !important;
}

[data-testid="stBottom"] > div {
    background: #081426 !important;
}

[data-testid="stBottomBlockContainer"] {
    background: #081426 !important;
}

[data-testid="stChatInput"] {
    background: #172943 !important;
    border: 1px solid #D4AF37 !important;
    border-radius: 14px !important;
}

/* ==========================================
   GLOBAL TEXT
========================================== */

.stApp p,
.stApp li,
.stApp label {
    color: #E8EDF5 !important;
}

.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4 {
    color: #F5D782 !important;
}

/* ==========================================
   SIDEBAR
========================================== */

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #101D32, #172943) !important;
    border-right: 1px solid rgba(212,175,55,0.35);
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] li {
    color: #E8EDF5 !important;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #F5D782 !important;
}

/* ==========================================
   HERO SECTION
========================================== */

.hero {
    background: linear-gradient(120deg, #142944, #203957);
    border: 1px solid rgba(212,175,55,0.5);
    border-radius: 20px;
    padding: 30px 20px;
    text-align: center;
    margin-bottom: 25px;
    box-shadow: 0 10px 35px rgba(0,0,0,0.25);
}

.hero h1 {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    font-size: 32px !important;
    font-weight: 700;
    margin-bottom: 10px;
}

.hero p {
    color: #E8EDF5 !important;
    font-size: 16px;
}

/* ==========================================
   INFORMATION CARDS
========================================== */

.info-card {
    background: #172943;
    border: 1px solid rgba(212,175,55,0.3);
    border-radius: 14px;
    padding: 18px;
    margin-bottom: 15px;
}

.info-card h3 {
    color: #F5D782 !important;
}

.info-card p {
    color: #E8EDF5 !important;
    font-size: 14px;
    line-height: 1.8;
}

/* ==========================================
   WELCOME CARD
========================================== */

.welcome-card {
    background: linear-gradient(120deg, #1B3553, #203B5C);
    border-left: 4px solid #D4AF37;
    border-radius: 14px;
    padding: 22px;
    margin: 18px 0;
}

.welcome-card h3 {
    color: #F5D782 !important;
}

.welcome-card p {
    color: #FFFFFF !important;
    line-height: 1.8;
}

/* ==========================================
   CHAT MESSAGE CONTAINER
========================================== */

[data-testid="stChatMessage"] {
    background: #172943 !important;
    border: 1px solid rgba(212,175,55,0.28) !important;
    border-radius: 15px !important;
    padding: 15px !important;
    margin-bottom: 14px !important;
}

/* Chat answer text */
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"],
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] li,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] span,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] td {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    opacity: 1 !important;
    line-height: 1.8;
}

/* Chat headings */
[data-testid="stChatMessage"] h1,
[data-testid="stChatMessage"] h2,
[data-testid="stChatMessage"] h3,
[data-testid="stChatMessage"] h4 {
    color: #F5D782 !important;
    -webkit-text-fill-color: #F5D782 !important;
}

/* Bold text */
[data-testid="stChatMessage"] strong,
[data-testid="stChatMessage"] b {
    color: #F5D782 !important;
    -webkit-text-fill-color: #F5D782 !important;
}

/* Chat tables */
[data-testid="stChatMessage"] table {
    width: 100% !important;
    border-collapse: collapse !important;
    background: #203957 !important;
}

[data-testid="stChatMessage"] th {
    background: #294664 !important;
    color: #F5D782 !important;
    border: 1px solid #50647C !important;
    padding: 10px !important;
}

[data-testid="stChatMessage"] td {
    color: #FFFFFF !important;
    border: 1px solid #50647C !important;
    padding: 10px !important;
}

/* ==========================================
   CHAT INPUT TEXT VISIBILITY
========================================== */

[data-testid="stChatInput"] textarea,
[data-testid="stChatInput"] textarea:focus {
    background: #172943 !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    caret-color: #FFD700 !important;
    opacity: 1 !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: #AAB7C8 !important;
    -webkit-text-fill-color: #AAB7C8 !important;
    opacity: 1 !important;
}

[data-testid="stChatInput"]:focus-within {
    border-color: #FFD700 !important;
    box-shadow: 0 0 0 2px rgba(255,215,0,0.15);
}

/* ==========================================
   SAMPLE QUESTION BUTTONS
========================================== */

.stButton > button {
    background: linear-gradient(135deg, #D4AF37, #F5D782) !important;
    color: #101D32 !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    min-height: 42px;
}

.stButton > button p {
    color: #101D32 !important;
    -webkit-text-fill-color: #101D32 !important;
}

.stButton > button:hover {
    background: #FFE49A !important;
}

/* ==========================================
   DIVIDER AND FOOTER
========================================== */

hr {
    border-color: rgba(212,175,55,0.25) !important;
}

.footer {
    text-align: center;
    color: #AAB7C8 !important;
    border-top: 1px solid rgba(212,175,55,0.25);
    padding-top: 20px;
    margin-top: 35px;
    font-size: 13px;
}

.footer p {
    color: #AAB7C8 !important;
}

/* Spinner */
.stSpinner > div {
    border-top-color: #D4AF37 !important;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD CHATBOT
# ==========================================

@st.cache_resource
def load_chatbot():
    return KapalkundalaChatbot()


# ==========================================
# SESSION STATE
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown(
        "<h1 style='text-align:center;'>📚 কপালকুণ্ডলা AI</h1>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<p style='text-align:center;color:#D4AF37;'>"
        "Literary Intelligence Assistant</p>",
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### 📖 বইয়ের পরিচিতি")

    st.markdown("""
    <div class="info-card">
        <h3>কপালকুণ্ডলা</h3>
        <p><b>লেখক:</b> বঙ্কিমচন্দ্র চট্টোপাধ্যায়</p>
        <p><b>ধরন:</b> বাংলা উপন্যাস</p>
        <p><b>ভাষা:</b> বাংলা</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 🤖 AI System")

    st.markdown("""
    <div class="info-card">
        <p><b>Architecture:</b> Retrieval-Augmented Generation</p>
        <p><b>Vector Search:</b> FAISS</p>
        <p><b>Embedding:</b> multilingual-e5-small</p>
        <p><b>LLM:</b> Groq</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 💡 কী জানতে পারবেন?")

    st.markdown("""
    - চরিত্র পরিচিতি
    - কাহিনির ব্যাখ্যা
    - গুরুত্বপূর্ণ ঘটনা
    - চরিত্রের সম্পর্ক
    - উপন্যাসভিত্তিক প্রশ্নোত্তর
    """)

    st.divider()

    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pending_question = None
        st.rerun()

    st.markdown("""
    <p style="text-align:center;color:#AAB7C8;font-size:12px;">
        Powered by RAG + FAISS + Groq
    </p>
    """, unsafe_allow_html=True)


# ==========================================
# MAIN HERO
# ==========================================

st.markdown("""
<div class="hero">
    <h1>📚 কপালকুণ্ডলা AI</h1>
    <p>বঙ্কিমচন্দ্রের কালজয়ী উপন্যাস নিয়ে আপনার বাংলা AI সাহিত্য সহকারী</p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# WELCOME SECTION
# ==========================================

if not st.session_state.messages:

    st.markdown("""
    <div class="welcome-card">
        <h3>✨ স্বাগতম!</h3>
        <p>
        আমি কপালকুণ্ডলা AI। এই উপন্যাসের বিষয়বস্তু থেকে
        প্রাসঙ্গিক তথ্য খুঁজে আপনার প্রশ্নের উত্তর দেওয়ার চেষ্টা করব।
        </p>
        <p>নিচে আপনার প্রশ্নটি বাংলায় লিখুন।</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 💬 কিছু নমুনা প্রশ্ন")

    sample_questions = [
        "কপালকুণ্ডলা উপন্যাসের প্রধান প্রধান চরিত্র কারা?",
        "কপালকুণ্ডলা কে?",
        "নবকুমার কে?",
        "কাপালিকের পরিচয় কী?"
    ]

    col1, col2 = st.columns(2)

    for index, question in enumerate(sample_questions):

        target_col = col1 if index % 2 == 0 else col2

        with target_col:
            if st.button(
                question,
                key=f"sample_{index}",
                use_container_width=True
            ):
                st.session_state.pending_question = question
                st.rerun()


# ==========================================
# DISPLAY CHAT HISTORY
# ==========================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# ==========================================
# CHAT INPUT
# ==========================================

user_input = st.chat_input(
    "এখানে বাংলায় আপনার প্রশ্ন লিখুন..."
)

question = user_input or st.session_state.pending_question


# ==========================================
# GENERATE ANSWER
# ==========================================

if question:

    st.session_state.pending_question = None

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        try:
            with st.spinner("📚 বই থেকে তথ্য খুঁজে উত্তর তৈরি হচ্ছে..."):

                chatbot = load_chatbot()
                answer = chatbot.ask(question)

            answer_text = (
                answer if isinstance(answer, str) else str(answer)
            )

            if not answer_text.strip():
                answer_text = "দুঃখিত, কোনো উত্তর পাওয়া যায়নি।"

            st.markdown(answer_text)

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer_text
            })

        except Exception as error:

            error_message = (
                "দুঃখিত! উত্তর তৈরি করতে সমস্যা হয়েছে। "
                "আবার চেষ্টা করুন।"
            )

            st.error(error_message)

            st.session_state.messages.append({
                "role": "assistant",
                "content": error_message
            })

            with st.expander("Technical Error Details"):
                st.exception(error)


# ==========================================
# FOOTER
# ==========================================

st.markdown("""
<div class="footer">
    <p>কপালকুণ্ডলা AI | Bengali Literature RAG Assistant</p>
    <p>Built with Python • Streamlit • FAISS • Groq</p>
</div>
""", unsafe_allow_html=True)
