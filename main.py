import streamlit as st

from llama_cpp import Llama

clip_model = "./models/gemma-4-E2B-it-IQ4_XS.gguf"


@st.cache_resource
def load_model():
    return Llama(model_path=clip_model, n_ctx=2048, n_gpu_layers=0)


llm = load_model()

st.title("Multimodal ai assistant")
with st.container(horizontal=True):
    st.button("write")
    st.button("plan")


if "Messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("what is up"):
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    response = f"Echo: {prompt}"
if prompt := st.chat_input(
    "say something and/or attach an image",
    # accept_file=True,
    # file_type=["jpg", "jpeg", "png", "pdf"],
):
    with st.chat_message("user"):
        # the prompt was captured by streamlit without need to crate a variable
        st.write(prompt)

    with st.chat_message("assistant"):
        response_stream = llm(
            prompt=f"user:, {prompt}\nAssistant", max_tokens=256, stream=True
        )

        def token_generator():
            for chunk in response_stream:
                yield chunk["choices"][0]["text"]  # type: ignore

        st.write_stream(token_generator)
