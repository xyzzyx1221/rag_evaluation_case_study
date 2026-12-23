import streamlit as st
from rag_system_pipeline_codes import url
from rag_system_pipeline_codes import chunker
from rag_system_pipeline_codes import dbstoragemanager
from rag_system_pipeline_codes import processing_manager
from rag_system_pipeline_codes import structuring_response_manager
from rag_system_pipeline_codes import get_the_answer
from rag_system_pipeline_codes import pdf_processing_manager
import tempfile
import uuid
import os
from rag_system_pipeline_codes import vectordatabasemanager
from audio_recorder_streamlit import audio_recorder
from pydub import AudioSegment            # To read/convert audio files
import io
from pydub.utils import which
from rag_system_pipeline_codes import transcribe_audio
from rag_system_pipeline_codes import ppt_processing_manager
st.title("💡 *Smart Research Engine*")
st.sidebar.title("Try These Things Using This Tool")
st.sidebar.write("""
📝 Research on blogs \n
🛍️ Summarize & evaluate product pages \n
📄 Research on multiple PDF \n
🗂️ Research on multiple ppt and pptx files \n
🌐 Research on multiple websites \n
🗣️  Multilingual support: Ask in any language and receive responses in the same language \n





**Note:** \n
The Loaded Content Get Erased As The Page Refreshes
""")
if "session_id" not in st.session_state: ## allocates unique id number to every new user which will be used to create isolated chromadb vector database for them
    st.session_state.session_id = str(uuid.uuid4())
    working_dir = os.path.dirname(os.path.abspath(__file__))
    vectordb_path = f"{working_dir}/vectordatabase/{st.session_state.session_id}"
    vectordatabasemanager(vectordb_path)
if "user_query" not in st.session_state:
    st.session_state.user_query = ""
## telling the audio segment the path of the ffmpeg which is used for reading and writting audio by the audiosegment thing
AudioSegment.converter = which("ffmpeg")
uploaded_url = st.text_input("Enter A Valid Url")
uploaded_content = st.file_uploader('Upload The Pdf', type=["pdf", "ppt", "pptx"])
## using session state to preserve the varibale created_vecdb_1 so that when the streamlit script reruns the varibale get defined again

##if ['created_vecdb_1'] not in st.session_state:
    ##st.session_state['created_vecdb_1'] = None


## this audio_recorder is a streamlit thing that builds a ui of microphone and captures and returns the raw audio bytes
col1, col2 = st.columns([17,1])
with col2:
    st.write("")
    st.write("")
    audio_bytes = audio_recorder(
        text=None,
        recording_color="#e7b626",
        neutral_color="#5aa36f",
        icon_name="microphone",
        icon_size="large"
    )
if audio_bytes:
    audio = AudioSegment.from_file(io.BytesIO(audio_bytes))  # Works with WAV, MP3, M4A, OGG, AAC, etc.
    wav_io = io.BytesIO()
    audio.export(wav_io, format="wav")
    wav_bytes = wav_io.getvalue()

    # Play in Streamlit
    #st.audio(wav_bytes, format="audio/wav")
    audio_to_text = transcribe_audio(wav_bytes) ## this calls the whisper model function and sends the raw audio bytes which is present in wav format that is supported by the whisper model and thus it understands it and transcribe it to text
    st.session_state.user_query = audio_to_text
with col1:
    user_query = st.text_input("Enter A Query", value=st.session_state.user_query) ## it will automatically fill the st.session_state.user_query which is storing the text of the audio given by the user
if uploaded_url.strip():  ## this will prevent the running of the function even when the url box is empty
    ## this session code will ensure :
    # that after the running of preprocessing_manager function once for an URL it stores the variable in the session state
    # and also checks for if user has given an url which is new
    # so this combination will help to solve the problem which is calling the preprocessing_manager function everytime user enters new query and clicks get_the_answer button
    if ("created_vecdb_1" not in st.session_state) or ("last_uploaded_url" not in st.session_state) or (st.session_state.get("last_uploaded_url") != uploaded_url):
        #these 3 conditions ensure that the both parts runs independently and stores their vectors in the same vectordatabase and also donot reruns again and again on the clicking of get_the_answer button by the user
        #if st.button('Process The url'):
        st.session_state.created_vecdb_1 = processing_manager(uploaded_url)
        st.session_state.last_uploaded_url = uploaded_url
        st.success("URL Processed Successfully")
    #created_vecdb_1 = processing_manager(uploaded_url)
    #st.success('URL Processed Successfully')
if uploaded_content is not None:
    if uploaded_content.type == "application/pdf":
        if ("created_vecdb_1" not in st.session_state) or ("last_uploaded_pdf" not in st.session_state) or (st.session_state.get("last_uploaded_pdf") != uploaded_content):
    #if "created_vecdb_1" not in st.session_state or st.session_state.uploaded_pdf != uploaded_pdf:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file: ## this ensures pdf path is extracted by the pdf given from user and that path is given to the function
                tmp_file.write(uploaded_content.read())
                pdf_path = tmp_file.name
        #pdf_bytes = uploaded_pdf.read()
            st.session_state.created_vecdb_1 = pdf_processing_manager(pdf_path)
            st.session_state.last_uploaded_pdf = uploaded_content
            st.success("PDF Processed Successfully")
    elif uploaded_content.type == "application/vnd.ms-powerpoint":
        if ("created_vecdb_1" not in st.session_state) or ("last_uploaded_ppt" not in st.session_state) or (st.session_state.get("last_uploaded_ppt") != uploaded_content):
    #if "created_vecdb_1" not in st.session_state or st.session_state.uploaded_pdf != uploaded_pdf:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".ppt") as tmp_file: ## this ensures ppt path is extracted by the pdf given from user and that path is given to the function
                tmp_file.write(uploaded_content.read())
                ppt_path = tmp_file.name
        #pdf_bytes = uploaded_pdf.read()
            st.session_state.created_vecdb_1 = ppt_processing_manager(ppt_path)
            st.session_state.last_uploaded_ppt = uploaded_content
            st.success("ppt Processed Successfully")
    elif uploaded_content.type == "application/vnd.openxmlformats-officedocument.presentationml.presentation":
        if ("created_vecdb_1" not in st.session_state) or ("last_uploaded_pptx" not in st.session_state) or (st.session_state.get("last_uploaded_pptx") != uploaded_content):
    #if "created_vecdb_1" not in st.session_state or st.session_state.uploaded_pdf != uploaded_pdf:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pptx") as tmp_file: ## this ensures ppt path is extracted by the pdf given from user and that path is given to the function
                tmp_file.write(uploaded_content.read())
                pptx_path = tmp_file.name
        #pdf_bytes = uploaded_pdf.read()
            st.session_state.created_vecdb_1 = ppt_processing_manager(pptx_path)
            st.session_state.last_uploaded_pptx = uploaded_content
            st.success("pptx Processed Successfully")
        #if user_query is not None:
if st.button('Get The Answer'):
    with st.spinner("Getting Your Answer"):
        answer = get_the_answer(st.session_state.created_vecdb_1, user_query)  ## here the created_vecdb_1 is showing not defined because the rerun of streamlit script and that time the created_vecdb is not defined
    st.success(f"Answer Of Your Question Is: \n\n  {answer}")

with st.expander("👨‍💻 About the Developer"):
    st.write("""
**Name:** Ranveer Raj    
**About:**  
- Pursuing B.Tech In NIT Raipur
- Builds AI-powered tools  
- Intrested In Building Complete Pipeline Of AI Products  
- Passionate about automation & AI  
""")
#else :
    #st.error('Please Give The Query')


    

