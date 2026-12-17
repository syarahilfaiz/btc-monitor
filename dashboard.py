import streamlit as st

pg = st.navigation([
    st.Page("crypto_view.py", title="Crypto", icon="🪙"),
    st.Page("pages/2_Saham_IDX.py", title="Saham IDX", icon="📊"),
])
pg.run()
