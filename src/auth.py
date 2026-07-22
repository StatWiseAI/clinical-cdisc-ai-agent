import streamlit as st


def login_gate(config) -> bool:
    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False

    if st.session_state.authenticated:
        return True

    st.title("🔐 Login")
    st.caption("Basic app protection for fast internal deployment. Replace later with SSO if needed.")
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")
    if st.button("Sign in", use_container_width=True):
        if username == config.app_username and password == config.app_password:
            st.session_state.authenticated = True
            st.rerun()
        else:
            st.error("Invalid credentials")
    return False
