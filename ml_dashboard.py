import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import textwrap

from pathlib import Path

from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB


# ---------------- DATASET PATH ----------------

DATA_PATH = Path(__file__).parent / "Iris.csv"

NUMERIC_COLUMNS = [
    "SepalLengthCm",
    "SepalWidthCm",
    "PetalLengthCm",
    "PetalWidthCm"
]


# ---------------- LOAD AND CLEAN DATA ----------------

@st.cache_data
def load_data():

    raw_df = pd.read_csv(DATA_PATH)

    required_columns = NUMERIC_COLUMNS + ["Species"]

    missing_columns = [
        col for col in required_columns
        if col not in raw_df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df = raw_df.copy()

    # Fill missing numerical values with column means
    for col in NUMERIC_COLUMNS:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

        df[col] = df[col].fillna(df[col].mean())

    # Fill missing species with mode
    df["Species"] = df["Species"].fillna(
        df["Species"].mode()[0]
    )

    # Remove duplicate rows
    df = df.drop_duplicates().copy()

    # Remove ID column
    df = df.drop(
        columns=["Id"],
        errors="ignore"
    )

    # Feature engineering
    scaler = MinMaxScaler()

    df[NUMERIC_COLUMNS] = scaler.fit_transform(
        df[NUMERIC_COLUMNS]
    )

    df["SepalArea"] = (
        df["SepalLengthCm"] * df["SepalWidthCm"]
    )

    df["PetalArea"] = (
        df["PetalLengthCm"] * df["PetalWidthCm"]
    )

    # Encode species
    encoder = LabelEncoder()

    df["Species"] = encoder.fit_transform(
        df["Species"].astype(str)
    )

    return raw_df, df, scaler, encoder


# ---------------- TRAIN MODELS ----------------

@st.cache_resource
def train_models():

    raw_df, df, scaler, encoder = load_data()

    X = df.drop(columns=["Species"])
    y = df["Species"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Decision Tree
    dt_model = DecisionTreeClassifier(
        random_state=42
    )

    dt_model.fit(X_train, y_train)

    dt_predictions = dt_model.predict(X_test)

    dt_accuracy = accuracy_score(
        y_test,
        dt_predictions
    )

    # Random Forest
    rf_model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    rf_model.fit(X_train, y_train)

    rf_predictions = rf_model.predict(X_test)

    rf_accuracy = accuracy_score(
        y_test,
        rf_predictions
    )

    return (
        dt_model,
        rf_model,
        X_test,
        y_test,
        dt_predictions,
        dt_accuracy,
        rf_accuracy
    )


# ================= ALL MODELS =================

@st.cache_resource
def train_all_models():

    raw_df, df, scaler, encoder = load_data()

    X = df.drop(columns=["Species"])
    y = df["Species"]

    # Same split as train_models()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=42
        ),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "SVM": SVC(),
        "Naive Bayes": GaussianNB()
    }

    accuracies = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        accuracies[name] = accuracy_score(y_test, model.predict(X_test))

    return models, accuracies


# ================= GRAPH SIZE CONTROL =================

def display_graph(fig):

    fig.set_size_inches(5, 4.5)
    fig.tight_layout(pad=1.2)

    col1, col2, col3 = st.columns([1, 2, 1])

    with col2:
        st.pyplot(fig, use_container_width=True)

    plt.close(fig)


# ================= COLORFUL TABLES =================

def show_table(data):

    html = (
        data.style
        .format(
            lambda v: f"{v:.4g}" if isinstance(v, float) else v,
            na_rep="None"
        )
        .set_table_styles([
            {"selector": "", "props": "width:100%; border-collapse:collapse; font-family:sans-serif; font-size:14px; color:#6B3F52;"},
            {"selector": "th, td", "props": "border:1px solid #F4C2D0; padding:10px; text-align:center; white-space:nowrap;"},
            {"selector": "thead th", "props": "background-color:#F4C2D0;"},
            {"selector": "tbody th, tbody td", "props": "background-color:#FDE8EF;"},
        ])
        .to_html()
    )

    st.html(f'<div style="overflow-x:auto;">{html}</div>')


# ================= BEST MODEL MESSAGE =================

def show_best_model(accuracies):

    best = max(accuracies.values())

    winners = [n for n, a in accuracies.items() if a == best]

    st.success(
        f"🏆 Highest accuracy: {', '.join(winners)} ({best * 100:.2f}%)"
    )


# ---------------- DASHBOARD ----------------

def show_dashboard():

    raw_df, df, scaler, encoder = load_data()

    (
        dt_model,
        rf_model,
        X_test,
        y_test,
        dt_predictions,
        dt_accuracy,
        rf_accuracy
    ) = train_models()

    st.title("🌸 Iris Bloom")

    st.caption(
        "Interactive Data Analytics Dashboard"
    )

    st.divider()

    # ---------------- MENU ----------------

    menu = st.sidebar.radio(
        "Navigation",
        [
            "Home",
            "Data Cleaning",
            "Feature Engineering",
            "EDA / Graphs",
            "Prediction",
            "Model Evaluation"
        ],
        key="dashboard_menu"
    )

    # ==================================================
    # HOME
    # ==================================================

    if menu == "Home":

        st.markdown(
            textwrap.dedent("""
            <h2 style="color:#AD7188; margin-bottom:0;">
                🏡 Home
            </h2>
            <p style="color:#956A7B; font-size:15px;">
                Explore the beauty of data with Iris Bloom 🌷
            </p>
            """),
            unsafe_allow_html=True
        )

        st.divider()

        # ==================================================
        # THREE FLOWER CARDS
        # ==================================================

        st.subheader("🌷 Explore Iris Species")

        # Convert scaled values back to original measurements
        profile_df = df.copy()

        profile_df[NUMERIC_COLUMNS] = scaler.inverse_transform(
            df[NUMERIC_COLUMNS]
        )

        profile_df["Species"] = encoder.inverse_transform(
            df["Species"].astype(int)
        )

        flower_info = [
            {
                "name": "Iris Setosa",
                "emoji": "🌸",
                "color": "#EBD8FA",
                "accent": "#9662B2",
                "description": "Small flowers with shorter petals."
            },
            {
                "name": "Iris Versicolor",
                "emoji": "🌺",
                "color": "#FCE0EC",
                "accent": "#C45D8A",
                "description": "Medium-sized flowers with moderate petals."
            },
            {
                "name": "Iris Virginica",
                "emoji": "🌷",
                "color": "#DFE9FF",
                "accent": "#6489C9",
                "description": "Flowers with comparatively larger petals."
            }
        ]

        # Match species labels without depending on hyphens,
        # underscores or the "Iris" prefix.
        def normalize_species(name):

            return (
                str(name)
                .lower()
                .replace("iris", "")
                .replace("-", "")
                .replace("_", "")
                .replace(" ", "")
            )

        flower_cols = st.columns(3, gap="medium")

        for col, info in zip(flower_cols, flower_info):

            expected_species = normalize_species(info["name"])

            actual_species = next(
                (
                    species
                    for species in encoder.classes_
                    if normalize_species(species) == expected_species
                ),
                None
            )

            if actual_species is None:
                st.error(
                    f"Species not found in dataset: {info['name']}"
                )
                continue

            species_data = profile_df[
                profile_df["Species"] == actual_species
            ]

            with col:

                st.markdown(
                    textwrap.dedent(f"""
                    <div style="
                        background:{info['color']};
                        border:1px solid {info['accent']};
                        border-radius:16px;
                        padding:17px;
                        min-height:215px;
                        box-shadow:0 4px 12px rgba(150,90,130,0.10);
                    ">
                        <div style="text-align:center;font-size:34px;">
                            {info['emoji']}
                        </div>
                        <h3 style="
                            text-align:center;
                            color:{info['accent']} !important;
                            margin:7px 0;
                        ">
                            {info['name']}
                        </h3>
                        <p style="
                            text-align:center;
                            color:#805365;
                            font-size:13px;
                        ">
                            {info['description']}
                        </p>
                        <hr style="border-color:{info['accent']}55;">
                        <p style="color:#805365;font-size:13px;">
                            <b>Records:</b> {len(species_data)}<br>
                            <b>Avg. Sepal Length:</b>
                            {species_data['SepalLengthCm'].mean():.2f} cm<br>
                            <b>Avg. Petal Length:</b>
                            {species_data['PetalLengthCm'].mean():.2f} cm
                        </p>
                    </div>
                    """),
                    unsafe_allow_html=True
                )

        st.write("")

        # ==================================================
        # KPI CARDS
        # ==================================================

        st.subheader("📌 Key Performance Indicators")

        kpi_cols = st.columns(4, gap="small")

        kpi_info = [
            ("🗂️", len(df), "Total Records"),
            ("🌸", df["Species"].nunique(), "Total Species"),
            ("📊", len(df.columns) - 1, "Total Features"),
            (
                "🏆",
                f"{max(train_all_models()[1].values()) * 100:.2f}%",
                "Best Accuracy"
            )
        ]

        for col, (emoji, value, label) in zip(kpi_cols, kpi_info):

            with col:

                st.markdown(
                    textwrap.dedent(f"""
                    <div style="
                        background:#F9DCE8;
                        border:1px solid #EDBBD0;
                        border-radius:15px;
                        padding:16px 8px;
                        text-align:center;
                        min-height:105px;
                    ">
                        <div style="font-size:23px;">{emoji}</div>
                        <h2 style="
                            color:#AD5D80;
                            margin:5px 0;
                        ">{value}</h2>
                        <p style="
                            color:#805365;
                            font-size:13px;
                            margin:0;
                        ">{label}</p>
                    </div>
                    """),
                    unsafe_allow_html=True
                )

        st.write("")

        # ==================================================
        # SPECIES DISTRIBUTION ONLY
        # ==================================================

        st.subheader("📊 Species Distribution")

        with st.container(border=True):

            counts = df["Species"].value_counts().sort_index()

            labels = encoder.inverse_transform(
                counts.index.to_numpy()
            )

            fig, ax = plt.subplots(figsize=(9, 3.5))

            sns.barplot(
                x=labels,
                y=counts.values,
                hue=labels,
                palette=[
                    "#D989A5",
                    "#F2AFC8",
                    "#B99AD9"
                ],
                legend=False,
                ax=ax
            )

            ax.set_title(
                "Iris Species Distribution",
                fontsize=14,
                fontweight="bold"
            )

            ax.set_xlabel("Species")
            ax.set_ylabel("Number of Records")

            for i, value in enumerate(counts.values):

                ax.text(
                    i,
                    value + 1,
                    str(value),
                    ha="center",
                    color="#805365",
                    fontweight="bold"
                )

            fig.tight_layout()

            st.pyplot(fig, use_container_width=True)

            plt.close(fig)

        st.write("")

        # ==================================================
        # ALL MODEL CARDS
        # ==================================================

        st.subheader("🤖 Model Performance")

        accuracies = train_all_models()[1]

        model_info = {
            "Decision Tree": ("🌳", "Uses simple decision rules"),
            "Random Forest": ("🌲", "Combines many decision trees"),
            "Logistic Regression": ("📈", "Linear classification model"),
            "KNN": ("👭", "Looks at the nearest flowers"),
            "SVM": ("✂️", "Finds boundaries between species"),
            "Naive Bayes": ("🎲", "Uses probability")
        }

        names = list(accuracies)

        for start in range(0, len(names), 3):

            cols = st.columns(3, gap="medium")

            for col, name in zip(cols, names[start:start + 3]):

                emoji, text = model_info[name]
                percent = accuracies[name] * 100

                with col:

                    st.html(
                        f'''
                        <div style="background:#FDE8EF;border:1px solid #F4C2D0;
                                    border-radius:14px;padding:16px;margin-bottom:8px;
                                    text-align:center;font-family:sans-serif;color:#6B3F52;">
                            <h3 style="margin:0 0 6px;">{emoji} {name}</h3>
                            <p style="font-size:13px;margin:0 0 10px;">{text}</p>
                            <div style="font-size:30px;margin-bottom:10px;">{percent:.2f}%</div>
                            <div style="background:#FFFFFF;border-radius:8px;height:8px;">
                                <div style="background:#E991AE;border-radius:8px;height:8px;width:{percent:.2f}%;"></div>
                            </div>
                        </div>
                        '''
                    )

        show_best_model(accuracies)

    # ==================================================
    # DATA CLEANING
    # ==================================================

    elif menu == "Data Cleaning":

        st.header("🧹 Data Cleaning")

        st.write(
            "This section displays the dataset before "
            "and after cleaning."
        )

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Original Dataset")

            show_table(raw_df.head())

            st.metric(
                "Original Records",
                len(raw_df)
            )

        with col2:

            st.subheader("Cleaned Dataset")

            show_table(df.head())

            st.metric(
                "Cleaned Records",
                len(df)
            )

        st.subheader("Missing Values Before Cleaning")

        missing = raw_df.isnull().sum()

        missing_df = pd.DataFrame({
            "Column": missing.index,
            "Missing Values": missing.values
        })

        show_table(missing_df)

        st.subheader("Cleaning Summary")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Missing Values",
            int(raw_df.isnull().sum().sum())
        )

        c2.metric(
            "Duplicate Rows",
            int(raw_df.duplicated().sum())
        )

        c3.metric(
            "Records After Cleaning",
            len(df)
        )

        st.success(
            "Missing values handled, duplicates removed "
            "and unnecessary ID column removed."
        )

    # ==================================================
    # FEATURE ENGINEERING
    # ==================================================

    elif menu == "Feature Engineering":

        st.header("⚙️ Feature Engineering")

        st.subheader("Feature Scaling")

        st.write(
            "MinMaxScaler scales the four numerical "
            "features into a common range."
        )

        st.subheader("New Features Created")

        st.markdown("""
        **1. Sepal Area**

        Sepal Length × Sepal Width

        **2. Petal Area**

        Petal Length × Petal Width
        """)

        st.subheader("Engineered Dataset")

        show_table(df.head())

        st.subheader("Feature Names")

        st.write(
            list(df.drop(columns=["Species"]).columns)
        )

    # ==================================================
    # EDA / GRAPHS
    # ==================================================

    elif menu == "EDA / Graphs":

        st.header("📊 Exploratory Data Analysis")

        graph = st.selectbox(
            "Select a graph to view",
            [
                "Histogram",
                "Species Count",
                "Species Percentage",
                "Box Plot",
                "Scatter Plot",
                "Correlation Heatmap"
            ]
        )

        fig, ax = plt.subplots(figsize=(9, 5))

        if graph == "Histogram":

            feature = st.selectbox(
                "Choose a feature",
                NUMERIC_COLUMNS
            )

            sns.histplot(
                df[feature],
                kde=True,
                ax=ax
            )

            ax.set_title(
                f"Distribution of {feature}"
            )

        elif graph == "Species Count":

            counts = (
                df["Species"]
                .value_counts()
                .sort_index()
            )

            labels = encoder.inverse_transform(
                counts.index.to_numpy()
            )

            ax.bar(
                labels,
                counts.values
            )

            ax.set_title("Number of Iris Species")
            ax.set_xlabel("Species")
            ax.set_ylabel("Count")

        elif graph == "Species Percentage":

            counts = (
                df["Species"]
                .value_counts()
                .sort_index()
            )

            labels = encoder.inverse_transform(
                counts.index.to_numpy()
            )

            ax.pie(
                counts.values,
                labels=labels,
                autopct="%1.1f%%",
                startangle=90
            )

            ax.set_title("Species Percentage")

        elif graph == "Box Plot":

            feature = st.selectbox(
                "Choose a feature",
                NUMERIC_COLUMNS
            )

            sns.boxplot(
                y=df[feature],
                ax=ax
            )

            ax.set_title(
                f"Box Plot of {feature}"
            )

        elif graph == "Scatter Plot":

            sns.scatterplot(
                data=df,
                x="SepalLengthCm",
                y="PetalLengthCm",
                hue="Species",
                palette="Set2",
                ax=ax
            )

            ax.set_title(
                "Sepal Length vs Petal Length"
            )

        elif graph == "Correlation Heatmap":

            sns.heatmap(
                df.corr(),
                annot=True,
                cmap="coolwarm",
                fmt=".2f",
                ax=ax
            )

            ax.set_title("Correlation Heatmap")

        display_graph(fig)

    # ==================================================
    # PREDICTION
    # ==================================================

    elif menu == "Prediction":

        st.header("🔮 Iris Flower Prediction")

        st.write(
            "Enter the flower measurements to predict "
            "its species."
        )

        with st.form("prediction_form"):

            col1, col2 = st.columns(2)

            with col1:

                sepal_length = st.number_input(
                    "Sepal Length (cm)",
                    min_value=0.1,
                    value=5.1
                )

                sepal_width = st.number_input(
                    "Sepal Width (cm)",
                    min_value=0.1,
                    value=3.5
                )

            with col2:

                petal_length = st.number_input(
                    "Petal Length (cm)",
                    min_value=0.1,
                    value=1.4
                )

                petal_width = st.number_input(
                    "Petal Width (cm)",
                    min_value=0.1,
                    value=0.2
                )

            model_choice = st.selectbox(
                "Select Prediction Model",
                list(train_all_models()[0])
            )

            predict_button = st.form_submit_button(
                "Predict Species",
                use_container_width=True
            )

        if predict_button:

            input_values = np.array([[
                sepal_length,
                sepal_width,
                petal_length,
                petal_width
            ]])

            # Apply training scaler
            scaled_values = scaler.transform(
                input_values
            )[0]

            # Create the same engineered features
            sepal_area = (
                scaled_values[0] * scaled_values[1]
            )

            petal_area = (
                scaled_values[2] * scaled_values[3]
            )

            final_input = pd.DataFrame(
                [[
                    scaled_values[0],
                    scaled_values[1],
                    scaled_values[2],
                    scaled_values[3],
                    sepal_area,
                    petal_area
                ]],
                columns=[
                    "SepalLengthCm",
                    "SepalWidthCm",
                    "PetalLengthCm",
                    "PetalWidthCm",
                    "SepalArea",
                    "PetalArea"
                ]
            )

            models, accuracies = train_all_models()

            predictions = {
                name: encoder.inverse_transform(
                    model.predict(final_input)
                )[0]
                for name, model in models.items()
            }

            st.success(
                f"🌸 Predicted Species: {predictions[model_choice]}"
            )

            st.subheader("All Model Predictions")

            show_table(pd.DataFrame({
                "Model": list(models),
                "Prediction": [predictions[n] for n in models],
                "Test Accuracy": [
                    f"{accuracies[n] * 100:.2f}%" for n in models
                ]
            }))

    # ==================================================
    # MODEL EVALUATION
    # ==================================================

    elif menu == "Model Evaluation":

        st.header("🎯 Model Evaluation")

        models, accuracies = train_all_models()

        show_table(pd.DataFrame({
            "Model": list(accuracies),
            "Test Accuracy": [
                f"{a * 100:.2f}%" for a in accuracies.values()
            ]
        }))

        st.subheader("Accuracy Comparison")

        fig, ax = plt.subplots()

        ax.bar(
            list(accuracies),
            [a * 100 for a in accuracies.values()],
            color="#F4A6C1"
        )

        ax.set_ylabel("Accuracy (%)")
        ax.set_title("Model Accuracy Comparison")
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

        display_graph(fig)

        st.subheader("Confusion Matrices")

        names = list(models)

        for start in range(0, len(names), 2):

            cols = st.columns(2)

            for col, name in zip(cols, names[start:start + 2]):

                cm = confusion_matrix(
                    y_test,
                    models[name].predict(X_test)
                )

                fig, ax = plt.subplots(figsize=(5, 4))

                sns.heatmap(
                    cm,
                    annot=True,
                    fmt="d",
                    cmap="RdPu",
                    xticklabels=encoder.classes_,
                    yticklabels=encoder.classes_,
                    ax=ax
                )

                ax.set_xlabel("Predicted Species")
                ax.set_ylabel("Actual Species")
                ax.set_title(f"{name} Confusion Matrix")
                fig.tight_layout()

                with col:
                    st.pyplot(fig)

                plt.close(fig)

        st.subheader("Model Comparison")

        show_best_model(accuracies)



# ================= DASHBOARD THEME =================

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #FFF5F8;
    color: #805365;
}

/* Headings */
h1, h2, h3 {
    color: #AD7188 !important;
    font-family: 'Trebuchet MS', sans-serif;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #FCE8EF;
    border-right: 1px solid #F2D0DC;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background-color: #FBE1E9;
    border: 1px solid #F0C5D3;
    border-radius: 18px;
    padding: 18px;
    box-shadow: 0 4px 12px rgba(180, 110, 140, 0.08);
}

/* Metric values */
div[data-testid="stMetricValue"] {
    color: #B76583 !important;
    font-weight: bold;
}

/* Select boxes */
.stSelectbox div[data-baseweb="select"] {
    background-color: #FFFFFF;
    border-radius: 12px;
}

/* Expanders */
.streamlit-expanderHeader {
    background-color: #FBE4EC;
    border-radius: 12px;
    color: #AD7188;
}

/* Tables */
div[data-testid="stDataFrame"] {
    background-color: #FFFFFF;
    border: 1px solid #F1D1DC;
    border-radius: 12px;
}

/* Cards */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FCEBF1;
    border: 1px solid #F1D1DC;
    border-radius: 18px;
    padding: 10px;
}

/* Buttons */
.stButton > button,
.stFormSubmitButton > button {
    background-color: #F4C9D7 !important;
    color: #89546A !important;
    border: 1px solid #EAB8C9;
    border-radius: 12px;
    font-weight: 600;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background-color: #EBAFC3 !important;
    color: #FFFFFF !important;
}

/* Alerts */
.stAlert {
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# ================= GRAPH THEME =================

sns.set_theme(
    style="whitegrid",
    palette=[
        "#E9A3B8",
        "#F2BDCD",
        "#D989A5",
        "#F6D5DF",
        "#C97996"
    ],
    rc={
        "axes.facecolor": "#FFFFFF",
        "figure.facecolor": "#FFFFFF",
        "axes.edgecolor": "#EBC6D3",
        "grid.color": "#F5E5EB",
        "text.color": "#805365",
        "axes.labelcolor": "#805365",
        "xtick.color": "#956A7B",
        "ytick.color": "#956A7B"
    }
)

plt.rcParams["figure.facecolor"] = "#FFFFFF"
plt.rcParams["axes.facecolor"] = "#FFFFFF"
plt.rcParams["axes.titlecolor"] = "#AD7188"
plt.rcParams["axes.labelcolor"] = "#805365"
plt.rcParams["xtick.color"] = "#956A7B"
