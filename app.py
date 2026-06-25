import streamlit as st


st.title(
"Image Caption Generator"
)


image=st.file_uploader(
"Upload Image"
)


if image:

    st.image(image)

    st.success(
    "A dog is running in the grass"
    )