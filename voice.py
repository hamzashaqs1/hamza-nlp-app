import streamlit as st
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from streamlit_mic_recorder import speech_to_text

# --- NLTK Setup ---
@st.cache_resource
def load_nltk():
    try:
        nltk.download('punkt', quiet=True)
        nltk.download('punkt_tab', quiet=True)
        nltk.download('averaged_perceptron_tagger', quiet=True)
        nltk.download('averaged_perceptron_tagger_eng', quiet=True)
        nltk.download('stopwords', quiet=True)
        nltk.download('wordnet', quiet=True)
        nltk.download('omw-1.4', quiet=True)
    except Exception as e:
        st.error(f"Error loading NLTK: {e}")

load_nltk()

# Initialize Tools
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

# POS Dictionary
POS_GUIDE = {
    'CC': ('Conjunction', 'Connects words (and, but).'),
    'CD': ('Number', 'Digits (one, 5).'),
    'DT': ('Determiner', 'Introduces a noun (the, a).'),
    'IN': ('Preposition', 'Shows relationship (in, on).'),
    'JJ': ('Adjective', 'Describes a noun (happy, big).'),
    'NN': ('Noun', 'Person, place, or thing.'),
    'NNP': ('Proper Noun', 'Specific names (London, Ali).'),
    'PRP': ('Pronoun', 'Words like I, you, he, she.'),
    'RB': ('Adverb', 'Modifies a verb (quickly).'),
    'VB': ('Verb', 'Action or state (run, is).'),
    'WP': ('Wh-Pronoun', 'Question words like What, Who.'),
    'WRB': ('Wh-Adverb', 'Question words like How, Where.'),
    'MD': ('Modal', 'Can, could, should, will.'),
    'TO': ('To', 'The word "to".'),
}

st.set_page_config(page_title="Hamza Advance NLP", page_icon="🤖", layout="wide")

# --- Professional Custom Styling ---
st.markdown("""
    <style>
    /* Main Background */
    .stApp {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        color: #ffffff;
    }

    /* Hide unnecessary elements */
    header {visibility: hidden;}
    .stAppDeployButton {display: none;}
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    /* INPUT BOX: White Background and Black Text */
    .stTextArea textarea {
        background-color: #ffffff !important;
        color: #000000 !important;
        -webkit-text-fill-color: #000000 !important;
        border: 2px solid #3fb950 !important;
        border-radius: 10px !important;
        font-size: 18px !important;
    }
    
    .stTextArea label p {
        color: #ffffff !important;
        font-weight: bold !important;
    }

    /* TABLE TEXT FIX: Stemming & Lemmatization visibility */
    [data-testid="stTable"] td {
        color: #ffffff !important;
    }
    [data-testid="stTable"] th {
        color: #3fb950 !important;
        background-color: rgba(255, 255, 255, 0.1) !important;
    }

    /* Tabs Styling */
    button[data-baseweb="tab"] p {
        color: #ffffff !important;
        font-weight: bold !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] p {
        color: #3fb950 !important;
    }

    /* SPEAK NOW BUTTON: Balanced Width Fix */
    div[data-testid="stVerticalBlock"] > div:has(iframe) {
        width: fit-content !important;
        min-width: 200px !important; /* Size increased for readability */
    }
    
    iframe[title="streamlit_mic_recorder.speech_to_text"] {
        width: 220px !important;
        height: 60px !important;
    }
    </style>
    """, unsafe_allow_html=True)

st.title("🤖 Hamza Advance NLP Project")
st.markdown("Analyze text using Voice or Typing with advance NLP techniques.")

# --- Session State for Voice ---
if "input_text" not in st.session_state:
    st.session_state.input_text = ""

# Voice Input Section
captured_text = speech_to_text(
    language='en', 
    start_prompt="Speak Now 🎤", 
    stop_prompt="Stop ⏹️", 
    key='speech_input',
    use_container_width=False
)

if captured_text:
    st.session_state.input_text = captured_text

# Text Area
user_input = st.text_area("Input Box:", value=st.session_state.input_text, height=120)

if user_input:
    tokens = word_tokenize(user_input)
    tab1, tab2, tab3, tab4 = st.tabs(["🔍 POS Tagging", "🚫 Stopwords", "🌱 Stemming", "🧬 Lemmatization"])

    with tab1:
        st.subheader("Parts of Speech Analysis")
        tags = nltk.pos_tag(tokens)
        cols = st.columns(4)
        for i, (word, tag) in enumerate(tags):
            # Check for tags in our dictionary
            info = POS_GUIDE.get(tag[:2], ("Other", "Specialized tag."))
            with cols[i % 4]:
                st.markdown(f"""
                <div style="background-color: #1e1e1e; padding: 12px; border-radius: 10px; border-left: 6px solid #3fb950; margin-bottom: 10px; border: 1px solid #333;">
                    <div style="color:#58a6ff; font-size: 18px; font-weight: bold;">{word}</div>
                    <div style="color:#3fb950; font-size: 15px; font-weight: bold; margin-top: 2px;">{info[0]}</div>
                </div>
                """, unsafe_allow_html=True)

    with tab2:
        st.subheader("Stopwords Identification")
        found_stops = [w for w in tokens if w.lower() in stop_words]
        clean_text = [w for w in tokens if w.lower() not in stop_words]
        st.write(f"**Found Stopwords:** {', '.join(set(found_stops)) if found_stops else 'None'}")
        st.write(f"**Cleaned Text:** {' '.join(clean_text)}")

    with tab3:
        st.subheader("Porter Stemming")
        stemmed = [{"Original": w, "Stemmed": stemmer.stem(w)} for w in tokens if w.isalpha()]
        if stemmed:
            st.table(stemmed)

    with tab4:
        st.subheader("WordNet Lemmatization")
        lems = [{"Original": w, "Lemmatized": lemmatizer.lemmatize(w, pos='v')} for w in tokens if w.isalpha()]
        if lems:
            st.table(lems)
else:
    st.info("Waiting for input... Use the mic or type above.")
