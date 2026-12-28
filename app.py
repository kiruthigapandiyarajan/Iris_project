import streamlit as st
import sqlite3
import hashlib
import secrets
import hmac
from pathlib import Path

from ml_dashboard import show_dashboard


# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Iris Bloom",
    page_icon="🌸",
    layout="wide"
)

DB_PATH = Path(__file__).parent / "iris_users.db"


# ---------------- DATABASE ----------------

def get_connection():
    return sqlite3.connect(DB_PATH)


def create_database():

    conn = get_connection()

    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            salt TEXT NOT NULL,
            password_hash TEXT NOT NULL
        )
    """)

    conn.commit()
    conn.close()


# ---------------- PASSWORD SECURITY ----------------

def hash_password(password, salt):

    password_bytes = password.encode("utf-8")
    salt_bytes = bytes.fromhex(salt)

    hashed = hashlib.pbkdf2_hmac(
        "sha256",
        password_bytes,
        salt_bytes,
        100000
    )

    return hashed.hex()


def register_user(username, email, password):

    salt = secrets.token_hex(16)

    password_hash = hash_password(password, salt)

    conn = get_connection()

    try:

        conn.execute("""
            INSERT INTO users
            (username, email, salt, password_hash)
            VALUES (?, ?, ?, ?)
        """, (username, email.lower(), salt, password_hash))

        conn.commit()
        return True, "Account created successfully!"

    except sqlite3.IntegrityError:

        return False, "This email is already registered."

    finally:
        conn.close()


def login_user(email, password):

    conn = get_connection()

    user = conn.execute("""
        SELECT username, email, salt, password_hash
        FROM users
        WHERE email = ?
    """, (email.lower(),)).fetchone()

    conn.close()

    if user is None:
        return False, None

    username, saved_email, salt, saved_hash = user

    entered_hash = hash_password(password, salt)

    if hmac.compare_digest(entered_hash, saved_hash):
        return True, username

    return False, None


# ---------------- SESSION STATE ----------------

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "username" not in st.session_state:
    st.session_state.username = ""


# ---------------- STYLING ----------------

st.markdown("""
<style>

.stApp {
    background-color: #f8f5f7;
}

h1, h2, h3 {
    color: #754b68;
}

.login-card {
    background-color: white;
    padding: 30px;
    border-radius: 18px;
}

div.stButton > button {
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)


# ---------------- CREATE DATABASE ----------------

create_database()


# ==================================================
#                    LOGIN PAGE
# ==================================================

if not st.session_state.logged_in:

    st.markdown(
        "<h1 style='text-align:center;'>🌸 Iris Bloom</h1>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<p style='text-align:center;color:#8d7083;'>"
        "Interactive Data Analytics Dashboard"
        "</p>",
        unsafe_allow_html=True
    )

    st.write("")

    left, center, right = st.columns([1, 1.5, 1])

    with center:

        st.markdown(
            "<h3 style='text-align:center;'>Welcome!</h3>",
            unsafe_allow_html=True
        )

        login_tab, register_tab = st.tabs(
            ["Login", "Create Account"]
        )

        # ---------------- LOGIN ----------------

        with login_tab:

            st.subheader("Login to your account")

            with st.form("login_form"):

                email = st.text_input(
                    "Email Address",
                    placeholder="Enter your email"
                )

                password = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Enter your password"
                )

                login_button = st.form_submit_button(
                    "Login",
                    use_container_width=True
                )

            if login_button:

                if not email or not password:

                    st.warning("Please enter your email and password.")

                else:

                    success, username = login_user(
                        email.strip(),
                        password
                    )

                    if success:

                        st.session_state.logged_in = True
                        st.session_state.username = username

                        st.success("Login successful!")
                        st.rerun()

                    else:

                        st.error("Invalid email or password.")

        # ---------------- REGISTRATION ----------------

        with register_tab:

            st.subheader("Create your account")

            with st.form("register_form"):

                username = st.text_input(
                    "Username",
                    placeholder="Enter your username"
                )

                new_email = st.text_input(
                    "Email Address",
                    placeholder="Enter your email"
                )

                new_password = st.text_input(
                    "Password",
                    type="password"
                )

                confirm_password = st.text_input(
                    "Confirm Password",
                    type="password"
                )

                terms = st.checkbox(
                    "I agree to create an account."
                )

                register_button = st.form_submit_button(
                    "Create Account",
                    use_container_width=True
                )

            if register_button:

                if not all([
                    username.strip(),
                    new_email.strip(),
                    new_password,
                    confirm_password
                ]):

                    st.warning("Please fill in all fields.")

                elif "@" not in new_email or "." not in new_email:

                    st.warning("Please enter a valid email address.")

                elif len(new_password) < 8:

                    st.warning(
                        "Password must contain at least 8 characters."
                    )

                elif new_password != confirm_password:

                    st.error("Passwords do not match.")

                elif not terms:

                    st.warning("Please accept the agreement.")

                else:

                    success, message = register_user(
                        username.strip(),
                        new_email.strip(),
                        new_password
                    )

                    if success:

                        st.success(message)
                        st.info("You can now log in.")

                    else:

                        st.error(message)

    st.stop()


# ==================================================
#                  MAIN WEBSITE
# ==================================================

st.sidebar.title("🌸 Iris Bloom")

st.sidebar.write(
    f"Welcome, {st.session_state.username}!"
)

st.sidebar.divider()

if st.sidebar.button(
    "Logout",
    use_container_width=True
):

    st.session_state.logged_in = False
    st.session_state.username = ""

    st.rerun()


# Show dashboard only after login
show_dashboard()

#css


st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #FFF5F8;
    color: #805365;
}

/* Main content */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Headings */
h1, h2, h3 {
    color: #AD7188 !important;
    font-family: 'Trebuchet MS', sans-serif;
}

/* Text */
p, label, span {
    color: #805365;
}

/* Input fields */
.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"] {
    background-color: #FFFFFF !important;
    color: #805365 !important;
    border: 1px solid #EBC6D3 !important;
    border-radius: 12px !important;
}

/* Buttons */
.stButton > button,
.stFormSubmitButton > button {
    background-color: #F4C9D7 !important;
    color: #89546A !important;
    border: 1px solid #EAB8C9 !important;
    border-radius: 12px;
    font-weight: 600;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background-color: #EBAFC3 !important;
    color: #FFFFFF !important;
    border-color: #EBAFC3 !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #FCE8EF;
    border-right: 1px solid #F2D0DC;
}

/* Cards */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FCEBF1;
    border: 1px solid #F1D1DC;
    border-radius: 18px;
    padding: 10px;
}

/* Tabs */
.stTabs [data-baseweb="tab"] {
    color: #AD7188;
    font-weight: 600;
}

/* Hide branding */
#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)
