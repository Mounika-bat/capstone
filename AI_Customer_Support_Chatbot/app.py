
import streamlit as st
import pandas as pd
import joblib
import os
from datetime import datetime
import matplotlib.pyplot as plt

# =====================================================
# PAGE CONFIG
# =====================================================
st.set_page_config(
    page_title="AI Customer Support Dashboard",
    page_icon="💜",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# LIGHT PURPLE UI DESIGN
# =====================================================
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #f7f4ff 0%, #f0eaff 45%, #faf8ff 100%);
    color: #30264d;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #eee7ff, #e6ddff);
    border-right: 1px solid #d8caff;
}

[data-testid="stSidebar"] * {
    color: #392765 !important;
}

h1, h2, h3, h4 {
    color: #38245e !important;
}

p, label, .stMarkdown {
    color: #51446d;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #e5dcff;
    padding: 20px;
    border-radius: 18px;
    box-shadow: 0 4px 15px rgba(110, 78, 170, 0.08);
}

div[data-testid="stMetricLabel"] {
    color: #77669b !important;
}

div[data-testid="stMetricValue"] {
    color: #5535a5 !important;
}

div[data-testid="stChatMessage"] {
    background: white;
    border: 1px solid #e8ddff;
    border-radius: 18px;
    padding: 14px;
    box-shadow: 0 3px 12px rgba(110, 78, 170, 0.05);
}

.stButton button {
    background: white;
    color: #6545ad;
    border: 1px solid #d9c9ff;
    border-radius: 12px;
    padding: 10px 14px;
    transition: 0.2s;
}

.stButton button:hover {
    background: #eee7ff;
    color: #4b2b95;
    border-color: #a98bff;
}

div[data-testid="stChatInput"] {
    background: white;
    border: 1px solid #d8c8ff;
    border-radius: 16px;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #e5dcff;
    border-radius: 14px;
}

hr {
    border-color: #e1d5ff;
}

div[data-testid="stAlert"] {
    border-radius: 14px;
}

.purple-banner {
    background: linear-gradient(120deg, #7552cc, #a17aef);
    padding: 28px;
    border-radius: 22px;
    color: white;
    margin-bottom: 20px;
}

.purple-banner h2 {
    color: white !important;
}

.purple-banner p {
    color: #f2eaff !important;
}

.small-note {
    color: #82729e;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# LOAD MODEL
# =====================================================
MODEL_PATH = "models/chatbot_model.pkl"

@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None

model = load_model()


# =====================================================
# BOT RESPONSES
# =====================================================
responses = {
    "greeting": "Hello! 👋 Welcome to AI Customer Support. How can I help you today?",
    "order_status": "📦 You can check your order status using your order ID on the Orders page.",
    "return": "🔄 To return a product, visit the Returns section on our website and submit a return request.",
    "refund": "💰 Refunds are processed after the request is approved. Please check your refund status in your account.",
    "payment": "💳 If your payment failed, please check your payment details and try again. If the amount was deducted, contact support.",
    "shipping": "🚚 You can track your shipment from the order tracking section. Delivery times may vary depending on your location.",
    "product_info": "🛍️ Please visit the product page to view product specifications, features, and details.",
    "account_login": "🔐 If you cannot log in, check your email and password. You can also use the Forgot Password option.",
    "complaint": "😟 I'm sorry to hear that you had a disappointing experience. Please share more details so we can help resolve it.",
    "thanks": "😊 You're welcome! I'm glad I could assist you. Feel free to ask if you need anything else.",
    "cancel_order": "❌ You can request order cancellation from the Orders section if your order is eligible for cancellation.",
    "human_agent": "👩‍💻 If you'd like to speak with a human support agent, please use the Contact Us or Help Center option on the service's website."
}


# =====================================================
# SENTIMENT ANALYSIS
# =====================================================
def analyze_sentiment(text):
    text = text.lower()

    positive_words = [
        "good", "great", "excellent", "happy", "love", "awesome",
        "thank", "thanks", "helpful", "perfect", "wonderful",
        "satisfied", "amazing", "best"
    ]

    negative_words = [
        "bad", "poor", "angry", "hate", "problem", "issue",
        "failed", "failure", "disappointed", "late", "wrong",
        "broken", "unhappy", "terrible", "complaint"
    ]

    positive_count = sum(word in text for word in positive_words)
    negative_count = sum(word in text for word in negative_words)

    if positive_count > negative_count:
        return "Positive"
    elif negative_count > positive_count:
        return "Negative"
    else:
        return "Neutral"


# =====================================================
# CHATBOT PREDICTION
# =====================================================
def get_response(user_text):
    text = user_text.lower().strip()

    # Thank-you detection
    thank_words = [
        "thank you", "thanks", "thank u", "thankyou",
        "thx", "appreciate your help"
    ]

    if any(word in text for word in thank_words):
        return responses["thanks"], "thanks", 1.0

    # Greeting detection
    greetings = ["hello", "hi", "hey", "good morning", "good evening"]

    if any(text == word or text.startswith(word + " ") for word in greetings):
        return responses["greeting"], "greeting", 1.0

    if model is None:
        return "Model file not found. Please train the model first.", "unknown", 0.0

    predicted_intent = model.predict([user_text])[0]
    probabilities = model.predict_proba([user_text])[0]
    confidence = float(max(probabilities))

    if confidence < 0.20:
        reply = (
            "🤔 I'm not completely sure I understood your question. "
            "Could you rephrase it or contact a human support agent for further assistance?"
        )
    else:
        reply = responses.get(predicted_intent, "Please rephrase your question.")

    return reply, predicted_intent, confidence


# =====================================================
# SESSION STATE
# =====================================================
if "messages" not in st.session_state:
    st.session_state.messages = []

if "analytics" not in st.session_state:
    st.session_state.analytics = []

if "pending_message" not in st.session_state:
    st.session_state.pending_message = None


# =====================================================
# SIDEBAR
# =====================================================
with st.sidebar:
    st.markdown("# 💜 AI Support")
    st.caption("Intelligent Customer Service")
    st.divider()

    page = st.radio(
        "Navigation",
        ["💬 Chat Assistant", "📊 Analytics Dashboard", "ℹ️ About Project"]
    )

    st.divider()

    st.markdown("### 🎯 Support Topics")

    topic_list = [
        "📦 Order Status",
        "🔄 Returns",
        "💰 Refunds",
        "💳 Payments",
        "🚚 Shipping",
        "🛍️ Products",
        "🔐 Account Login",
        "😟 Complaints",
        "❌ Cancel Order",
        "👩‍💻 Human Agent"
    ]

    for topic in topic_list:
        st.markdown(f"- {topic}")

    st.divider()

    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.analytics = []
        st.session_state.pending_message = None
        st.rerun()

    st.markdown(
        '<p class="small-note">Built with Python, NLP & Machine Learning</p>',
        unsafe_allow_html=True
    )


# =====================================================
# CHAT ASSISTANT
# =====================================================
if page == "💬 Chat Assistant":

    st.markdown("""
    <div class="purple-banner">
        <h2>💜 Welcome to AI Support</h2>
        <p>Your smart virtual assistant is ready to help with your customer queries.</p>
    </div>
    """, unsafe_allow_html=True)

    # Top metrics
    total_messages = len(st.session_state.analytics)

    if total_messages:
        avg_conf = sum(x["Confidence"] for x in st.session_state.analytics) / total_messages
        positive_total = sum(x["Sentiment"] == "Positive" for x in st.session_state.analytics)
    else:
        avg_conf = 0
        positive_total = 0

    k1, k2, k3 = st.columns(3)
    k1.metric("💬 Total Queries", total_messages)
    k2.metric("🧠 Avg Confidence", f"{avg_conf:.1%}")
    k3.metric("😊 Positive Messages", positive_total)

    st.divider()

    st.markdown("### 💬 Conversation")

    # Suggested prompts
    if len(st.session_state.messages) == 0:
        st.markdown("#### ✨ Try asking")

        suggestions = [
            "📦 Where is my order?",
            "💰 I want a refund",
            "🔐 I cannot log in",
            "🔄 How can I return my product?"
        ]

        cols = st.columns(2)

        for i, suggestion in enumerate(suggestions):
            if cols[i % 2].button(suggestion, key=f"suggestion_{i}", use_container_width=True):
                st.session_state.pending_message = suggestion.split(" ", 1)[1]
                st.rerun()

    # Display conversation
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            if message["role"] == "assistant" and "intent" in message:
                st.caption(
                    f"🎯 Intent: {message['intent']}  •  🧠 Confidence: {message['confidence']:.1%}"
                )

    # Input
    typed_prompt = st.chat_input("Type your question here...")

    prompt = typed_prompt

    if st.session_state.pending_message:
        prompt = st.session_state.pending_message
        st.session_state.pending_message = None

    if prompt:

        st.session_state.messages.append({
            "role": "user",
            "content": prompt
        })

        sentiment = analyze_sentiment(prompt)
        reply, intent, confidence = get_response(prompt)

        st.session_state.messages.append({
            "role": "assistant",
            "content": reply,
            "intent": intent,
            "confidence": confidence
        })

        st.session_state.analytics.append({
            "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Message": prompt,
            "Intent": intent,
            "Confidence": confidence,
            "Sentiment": sentiment
        })

        st.rerun()


# =====================================================
# ANALYTICS DASHBOARD
# =====================================================
elif page == "📊 Analytics Dashboard":

    st.markdown("""
    <div class="purple-banner">
        <h2>📊 Analytics Overview</h2>
        <p>Explore chatbot performance, customer sentiment, and conversation patterns.</p>
    </div>
    """, unsafe_allow_html=True)

    data = pd.DataFrame(st.session_state.analytics)

    if data.empty:
        st.info("💬 No analytics yet. Start chatting to generate dashboard insights.")

    else:

        total_queries = len(data)
        avg_confidence = data["Confidence"].mean()
        unique_intents = data["Intent"].nunique()
        positive_count = (data["Sentiment"] == "Positive").sum()
        negative_count = (data["Sentiment"] == "Negative").sum()
        neutral_count = (data["Sentiment"] == "Neutral").sum()

        # KPI Cards
        st.markdown("### 📌 Key Metrics")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("💬 Total Queries", total_queries)
        c2.metric("🧠 Avg Confidence", f"{avg_confidence:.1%}")
        c3.metric("🎯 Intents Detected", unique_intents)
        c4.metric("😊 Positive", positive_count)

        st.divider()

        # Intent Distribution
        st.markdown("### 🎯 Intent Distribution")

        intent_counts = data["Intent"].value_counts()

        fig1, ax1 = plt.subplots(figsize=(9, 4))
        intent_counts.sort_values().plot(kind="barh", ax=ax1)
        ax1.set_xlabel("Number of Queries")
        ax1.set_ylabel("Intent")
        ax1.set_title("Customer Query Intent")
        fig1.tight_layout()

        st.pyplot(fig1)
        plt.close(fig1)

        st.divider()

        # Sentiment Overview
        st.markdown("### 💜 Customer Sentiment")

        sentiment_counts = pd.Series({
            "Positive": positive_count,
            "Neutral": neutral_count,
            "Negative": negative_count
        })

        col_chart, col_summary = st.columns([2, 1])

        with col_chart:
            fig2, ax2 = plt.subplots(figsize=(5, 4))

            sentiment_counts.plot(
                kind="pie",
                autopct="%1.1f%%",
                startangle=90,
                ax=ax2,
                wedgeprops={"width": 0.42}
            )

            ax2.set_ylabel("")
            ax2.set_title("Sentiment Distribution")
            fig2.tight_layout()

            st.pyplot(fig2)
            plt.close(fig2)

        with col_summary:
            st.markdown("#### Sentiment Summary")
            st.metric("😊 Positive", positive_count)
            st.metric("😐 Neutral", neutral_count)
            st.metric("😟 Negative", negative_count)

        st.divider()

        # Confidence Trend
        st.markdown("### 🧠 Confidence Trend")

        confidence_chart = data[["Confidence"]].copy()
        confidence_chart.index = range(1, len(confidence_chart) + 1)
        confidence_chart.index.name = "Query Number"

        st.line_chart(confidence_chart)

        st.divider()

        # Recent messages
        st.markdown("### 🕒 Recent Customer Queries")

        recent_data = data.sort_values("Time", ascending=False)

        st.dataframe(
            recent_data,
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        # Download
        st.markdown("### 📥 Export Analytics")

        csv_data = data.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇️ Download Analytics CSV",
            data=csv_data,
            file_name="customer_support_analytics.csv",
            mime="text/csv",
            use_container_width=True
        )


# =====================================================
# ABOUT PROJECT
# =====================================================
elif page == "ℹ️ About Project":

    st.markdown("""
    <div class="purple-banner">
        <h2>ℹ️ About the Project</h2>
        <p>Intelligent Customer Support Automation using Machine Learning & NLP</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 💡 Project Overview")

    st.write(
        "This application uses Natural Language Processing and Machine Learning "
        "to identify customer questions and provide automated responses "
        "for common support requests."
    )

    st.markdown("### ⚙️ Technologies Used")

    tech1, tech2, tech3 = st.columns(3)

    tech1.markdown("**🐍 Python**")
    tech1.caption("Core programming")

    tech2.markdown("**🧠 Scikit-learn**")
    tech2.caption("Machine learning")

    tech3.markdown("**💜 Streamlit**")
    tech3.caption("Dashboard UI")

    tech4, tech5, tech6 = st.columns(3)

    tech4.markdown("**🔤 TF-IDF**")
    tech4.caption("Text vectorization")

    tech5.markdown("**📊 Pandas**")
    tech5.caption("Data analysis")

    tech6.markdown("**📦 Joblib**")
    tech6.caption("Model storage")

    st.divider()

    st.markdown("### 🔄 How It Works")

    st.markdown("""
    1. Customer enters a message.
    2. The text is processed and converted into numerical features.
    3. The trained ML model predicts the customer's intent.
    4. The chatbot selects the matching response.
    5. The application records query analytics and estimated sentiment.
    """)

    st.markdown("### 🎯 Supported Intents")

    st.write(
        "Greeting • Order Status • Return • Refund • Payment • Shipping • "
        "Product Information • Account Login • Complaint • Thanks • "
        "Cancel Order • Human Agent"
    )

    st.divider()

    if model is not None:
        st.success("✅ ML Model loaded successfully.")
    else:
        st.error("❌ ML model not found. Please run train_model.py.")

    st.caption("AI Customer Support — Academic Project")
