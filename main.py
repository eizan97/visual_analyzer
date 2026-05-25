from typing import Any
import base64
import streamlit as st
from llama_cpp import Llama
from llama_cpp.llama_chat_format import Llava15ChatHandler

clip_model = "./models/gemma-4-E2B-it-IQ4_XS.gguf"
mmproj_model = "./models/mmproj-F16.gguf"


@st.cache_resource
def load_model():
    chat_handler = Llava15ChatHandler(clip_model_path=mmproj_model)
    return Llama(
        model_path=clip_model,
        n_ctx=2048,
        n_gpu_layers=0,
        chat_handler=chat_handler,
    )


llm = load_model()

st.title("Multimodal AI Assistant")

if prompt := st.chat_input("what is up"):
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    response = f"Echo: {prompt}"
if prompt := st.chat_input(
    "say something and/or attach images",
    accept_file="multiple",
    file_type=["jpg", "jpeg", "png"],
):
    with st.chat_message("user"):
        st.write(prompt.text)
        if prompt.files:
            for file in prompt.files:
                st.image(file, width=150)

    content_list: list[dict[str, Any]] = [{"type": "text", "text": prompt.text}]

    if prompt.files:
        for uploaded_file in prompt.files:
            file_bytes = uploaded_file.read()
            base64_image = base64.b64encode(file_bytes).decode("utf-8")
            data_url = (
                f"data:image/{uploaded_file.type.split('/')[-1]};base64,{base64_image}"
            )

            content_list.append({"type": "image_url", "image_url": {"url": data_url}})

    messages = [{"role": "user", "content": content_list}]

    with st.chat_message("assistant"):
        response_stream = llm.create_chat_completion(
            messages=messages,  # type: ignore
            max_tokens=256,
            stream=True,
        )

        def token_generator():
            for chunk in response_stream:
                delta = chunk["choices"][0].get("delta", {})  # type: ignore
                if "content" in delta:
                    yield delta["content"]

        st.write_stream(token_generator)
