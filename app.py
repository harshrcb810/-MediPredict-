import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Custom CSS for professional styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    /* Main app styling */
    .stApp {
        background-color: #1E1E1E;
        color: #F5F5F5;
        font-family: 'Inter', sans-serif;
    }

    /* Title */
    h1 {
        font-size: 32px;
        font-weight: 700;
        color: #F5F5F5;
        margin-bottom: 16px;
    }

    /* Headers */
    h2 {
        font-size: 24px;
        font-weight: 600;
        color: #F5F5F5;
    }

    /* Subheaders */
    h3 {
        font-size: 18px;
        font-weight: 500;
        color: #F5F5F5;
    }

    /* Body text */
    .stMarkdown, .stText, p {
        font-size: 16px;
        font-weight: 400;
        color: #F5F5F5;
    }

    /* Sidebar styling */
    .css-1d391kg {
        background-color: #2A2A2A;
    }
    .stSelectbox > label {
        font-size: 16px;
        font-weight: 500;
        color: #F5F5F5;
    }
    .stSelectbox > div > div {
        background-color: #3A3A3A;
        color: #F5F5F5;
        border-radius: 8px;
    }
    .stSelectbox > div > div:hover {
        background-color: #007BFF;
    }

    /* Card-like containers */
    .card {
        background-color: #2A2A2A;
        padding: 20px;
        border-radius: 12px;
        margin-bottom: 20px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }

    /* Input fields */
    .stNumberInput > label, .stSelectbox > label {
        font-size: 16px;
        font-weight: 500;
        color: #F5F5F5;
    }
    .stNumberInput > div > input, .stSelectbox > div > div {
        background-color: #3A3A3A;
        color: #F5F5F5;
        border: 1px solid #007BFF;
        border-radius: 8px;
    }

    /* Buttons */
    .stButton > button {
        background-color: #007BFF;
        color: #F5F5F5;
        font-size: 16px;
        font-weight: 500;
        border-radius: 8px;
        padding: 10px 20px;
        border: none;
    }
    .stButton > button:hover {
        background-color: #0056b3;
    }

    /* Warning and success messages */
    .stAlert {
        background-color: #3A3A3A;
        border-radius: 8px;
        color: #F5F5F5;
    }

    /* Dataframe styling */
    .stDataFrame {
        background-color: #2A2A2A;
        border-radius: 8px;
    }
    .stDataFrame table {
        color: #F5F5F5;
    }
</style>
""", unsafe_allow_html=True)

# Define pickle file paths
PICKLE_PATHS = {
    "Diabetes": r"C:\Users\91810\Desktop\last try python\diabetes.pkl",
    "Cardiovascular": r"C:\Users\91810\Desktop\last try python\cardiovascular.pkl",
    "Alzheimer's": r"C:\Users\91810\Desktop\last try python\alzheimers.pkl"
}


# Load saved data
@st.cache_data
def load_data():
    saved_data = {}
    for dataset_name, path in PICKLE_PATHS.items():
        try:
            with open(path, 'rb') as f:
                saved_data[dataset_name] = pickle.load(f)
        except Exception as e:
            st.error(f"❌ Error loading {dataset_name} model: {e}")
    return saved_data


# Function to create confusion matrix (placeholder)
def plot_confusion_matrix(y_test, y_pred, dataset_name):
    cm = np.zeros((2, 2))  # Placeholder
    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=['Predicted Negative', 'Predicted Positive'],
        y=['Actual Negative', 'Actual Positive'],
        colorscale='Blues',
        showscale=True,
        text=cm,
        texttemplate="%{text}",
        textfont={"size": 20}
    ))
    fig.update_layout(
        title=f"{dataset_name} Confusion Matrix",
        xaxis_title="Predicted",
        yaxis_title="Actual",
        width=400,
        height=400,
        title_font=dict(family="Inter", size=18, color="#F5F5F5"),
        xaxis_title_font=dict(family="Inter", size=16, color="#F5F5F5"),
        yaxis_title_font=dict(family="Inter", size=16, color="#F5F5F5"),
        paper_bgcolor="#2A2A2A",
        plot_bgcolor="#2A2A2A",
        font=dict(color="#F5F5F5")
    )
    return fig


# Function to create feature importance plot
def plot_feature_importance(features, importances, dataset_name):
    df = pd.DataFrame({'Feature': features, 'Importance': importances})
    df = df.sort_values('Importance', ascending=True)
    fig = px.bar(df, x='Importance', y='Feature', orientation='h',
                 title=f"{dataset_name} - Top Feature Importances")
    fig.update_layout(
        xaxis_title="Importance",
        yaxis_title="Feature",
        height=500,
        title_font=dict(family="Inter", size=18, color="#F5F5F5"),
        xaxis_title_font=dict(family="Inter", size=16, color="#F5F5F5"),
        yaxis_title_font=dict(family="Inter", size=16, color="#F5F5F5"),
        paper_bgcolor="#2A2A2A",
        plot_bgcolor="#2A2A2A",
        font=dict(color="#F5F5F5")
    )
    return fig


# Function to create ROC curve (placeholder)
def plot_roc_curve(dataset_name):
    fpr = np.linspace(0, 1, 100)
    tpr = np.linspace(0, 1, 100)  # Placeholder
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fpr, y=tpr, name='ROC Curve', line=dict(color='#007BFF')))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(dash='dash', color='#F5F5F5'), name='Random'))
    fig.update_layout(
        title=f"{dataset_name} ROC Curve",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        width=400,
        height=400,
        title_font=dict(family="Inter", size=18, color="#F5F5F5"),
        xaxis_title_font=dict(family="Inter", size=16, color="#F5F5F5"),
        yaxis_title_font=dict(family="Inter", size=16, color="#F5F5F5"),
        paper_bgcolor="#2A2A2A",
        plot_bgcolor="#2A2A2A",
        font=dict(color="#F5F5F5")
    )
    return fig


# Main app
def main():
    st.set_page_config(page_title="Medical Prediction System", layout="wide")

    # Load data
    saved_data = load_data()

    if not saved_data:
        st.error("❌ No models loaded. Please ensure pickle files are in the correct directory.")
        return

    # Sidebar for navigation
    st.sidebar.title("🔬 Medical Prediction System")
    st.sidebar.markdown("Navigate through the application to explore model performance or make predictions.")
    page = st.sidebar.selectbox(
        "Select a Section:",
        ["Home", "Model Performance"],
        format_func=lambda x: f"🏠 {x}" if x == "Home" else f"📊 {x}"
    )

    # Home Page
    if page == "Home":
        st.title("🎯 Medical Prediction System")
        st.markdown("""
        <div class="card">
            <h2>Welcome to the Medical Prediction System</h2>
            <p>This application leverages advanced machine learning models to predict the risk of <b>Diabetes</b>, <b>Cardiovascular Disease</b>, and <b>Alzheimer's Disease</b>. Use the tools below to make predictions or explore model performance metrics.</p>
            <p><b>Features:</b></p>
            <ul>
                <li><b>Predict Disease Risk</b>: Enter patient data to assess risk for three major diseases.</li>
                <li><b>Model Insights</b>: View performance metrics, feature importance, and visualizations.</li>
                <li><b>Educational Tool</b>: Designed for informational purposes; always consult a healthcare professional for medical advice.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

        # Disease Descriptions
        st.subheader("About the Diseases")
        with st.expander("Diabetes", expanded=False):
            st.markdown("""
            <div class="card">
                <h3>Diabetes</h3>
                <p><b>Diabetes</b> is a chronic condition affecting how your body processes blood sugar (glucose). It can lead to serious health complications if not managed properly.</p>
                <ul>
                    <li><b>Type 1</b>: Autoimmune condition where the body attacks insulin-producing cells.</li>
                    <li><b>Type 2</b>: More common, caused by insulin resistance or insufficient insulin production.</li>
                    <li><b>Key Risk Factors</b>: Obesity, family history, sedentary lifestyle, and high blood pressure.</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        with st.expander("Cardiovascular Disease", expanded=False):
            st.markdown("""
            <div class="card">
                <h3>Cardiovascular Disease</h3>
                <p><b>Cardiovascular Disease</b> encompasses conditions affecting the heart and blood vessels, such as coronary artery disease and heart failure.</p>
                <ul>
                    <li><b>Symptoms</b>: Chest pain, shortness of breath, fatigue.</li>
                    <li><b>Key Risk Factors</b>: High cholesterol, hypertension, smoking, and diabetes.</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        with st.expander("Alzheimer's Disease", expanded=False):
            st.markdown("""
            <div class="card">
                <h3>Alzheimer's Disease</h3>
                <p><b>Alzheimer's Disease</b> is a progressive neurodegenerative disorder that affects memory, thinking, and behavior.</p>
                <ul>
                    <li><b>Symptoms</b>: Memory loss, confusion, difficulty with daily tasks.</li>
                    <li><b>Key Risk Factors</b>: Age, genetics, head injuries, and cardiovascular health.</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

        # Prediction Section
        st.subheader("🔮 Make a Prediction")
        disease_options = list(saved_data.keys())
        disease = st.selectbox("Select Disease to Predict:", disease_options, index=0 if disease_options else None)

        if disease:
            data = saved_data[disease]
            features = data['features']
            st.markdown(f"""
            <div class="card">
                <h3>Enter Patient Data for {disease} Prediction</h3>
                <p>Please provide the following information. Ensure values are within the specified ranges based on the dataset.</p>
            </div>
            """, unsafe_allow_html=True)

            # User input form
            user_input = []
            for feature in features:
                min_val = float(data['X'][feature].min())
                max_val = float(data['X'][feature].max())

                # Handle categorical features
                if disease == "Cardiovascular" and feature in ['chestpain', 'restingrelectro', 'slope', 'thal']:
                    options = {
                        'chestpain': {0: 'Typical Angina', 1: 'Atypical Angina', 2: 'Non-anginal Pain',
                                      3: 'Asymptomatic'},
                        'restingrelectro': {0: 'Normal', 1: 'ST-T Wave Abnormality', 2: 'Left Ventricular Hypertrophy'},
                        'slope': {0: 'Upsloping', 1: 'Flat', 2: 'Downsloping'},
                        'thal': {0: 'Normal', 1: 'Fixed Defect', 2: 'Reversible Defect'}
                    }
                    value = st.selectbox(f"{feature}", list(options[feature].values()),
                                         help=f"Select the appropriate category for {feature}.")
                    user_input.append(list(options[feature].keys())[list(options[feature].values()).index(value)])
                elif disease == "Alzheimer's" and feature == 'M/F':
                    value = st.selectbox(f"{feature}", ['Male', 'Female'], help="Select the patient's gender.")
                    user_input.append(1 if value == 'Male' else 0)
                else:
                    user_input.append(st.number_input(
                        f"{feature}",
                        min_value=min_val,
                        max_value=max_val,
                        value=None,
                        placeholder=f"Enter value ({min_val:.1f} to {max_val:.1f})",
                        help=f"Enter a value between {min_val:.1f} and {max_val:.1f}."
                    ))

            if st.button("Predict Risk"):
                try:
                    if None in user_input:
                        st.error("❌ Please fill in all required fields.")
                    else:
                        X_user = np.array([user_input])
                        X_user_scaled = data['scaler'].transform(X_user)
                        prediction = data['model'].predict(X_user_scaled)[0]
                        probabilities = data['model'].predict_proba(X_user_scaled)[0]

                        # Display results
                        st.markdown(f"""
                        <div class="card">
                            <h3>Prediction Results</h3>
                        """, unsafe_allow_html=True)
                        if disease == "Diabetes":
                            result_text = "Diabetic" if prediction == 1 else "Not Diabetic"
                            condition = "Diabetes"
                        elif disease == "Cardiovascular":
                            result_text = "Heart Disease" if prediction == 1 else "No Heart Disease"
                            condition = "Heart Disease"
                        else:
                            result_text = "Alzheimer's Risk" if prediction == 1 else "No Alzheimer's Risk"
                            condition = "Alzheimer's Disease"

                        st.success(f"📊 Prediction: {result_text}")
                        st.markdown(f"""
                            <p><b>Probability of {condition}</b>: {probabilities[1]:.1%}</p>
                            <p><b>Probability of No {condition}</b>: {probabilities[0]:.1%}</p>
                        """, unsafe_allow_html=True)

                        # Risk assessment
                        risk_prob = probabilities[1]
                        if risk_prob < 0.3:
                            risk_level = "🟢 Low Risk"
                        elif risk_prob < 0.7:
                            risk_level = "🟡 Moderate Risk"
                        else:
                            risk_level = "🔴 High Risk"

                        st.markdown(f"<p><b>Risk Level</b>: {risk_level}</p>", unsafe_allow_html=True)
                        st.warning(
                            "⚕ Note: This is for educational purposes only. Consult a healthcare professional for medical advice.")

                        # Display input values
                        st.markdown("<h3>Input Values</h3>", unsafe_allow_html=True)
                        input_df = pd.DataFrame([user_input], columns=features)
                        st.dataframe(input_df)
                        st.markdown("</div>", unsafe_allow_html=True)

                except Exception as e:
                    st.error(f"❌ Error making prediction: {e}")

        # Dataset Summary
        st.subheader("Dataset Summary")
        summary_data = []
        for dataset_name, data in saved_data.items():
            summary_data.append({
                'Dataset': dataset_name,
                'Samples': data['X'].shape[0],
                'Features': len(data['features']),
                'Accuracy': f"{data['metrics']['accuracy']:.4f}",
                'F1-Score': f"{data['metrics']['f1_score']:.4f}"
            })
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(summary_data))
        st.markdown('</div>', unsafe_allow_html=True)

    # Model Performance Page
    elif page == "Model Performance":
        st.title("📊 Model Performance Insights")
        st.markdown("""
        <div class="card">
            <h2>Model Performance Insights</h2>
            <p>Explore the performance metrics and visualizations for the machine learning models used in this system.</p>
        </div>
        """, unsafe_allow_html=True)

        # Model comparison
        st.subheader("Model Comparison Across Diseases")
        metrics_data = []
        for dataset_name, data in saved_data.items():
            metrics = data['metrics']
            metrics_data.append({
                'Dataset': dataset_name,
                'Accuracy': metrics['accuracy'],
                'Precision': metrics['precision'],
                'Recall': metrics['recall'],
                'F1-Score': metrics['f1_score'],
                'ROC-AUC': metrics['roc_auc']
            })

        if metrics_data:
            metrics_df = pd.DataFrame(metrics_data)
            fig = make_subplots(
                rows=2, cols=3,
                subplot_titles=['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
            )

            for i, metric in enumerate(['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC'], 1):
                fig.add_trace(
                    go.Bar(
                        x=metrics_df['Dataset'],
                        y=metrics_df[metric],
                        name=metric,
                        marker_color=['#007BFF', '#FF6B6B', '#28A745'][:len(metrics_df)]
                    ),
                    row=(i - 1) // 3 + 1, col=(i - 1) % 3 + 1
                )
                fig.update_yaxes(range=[0, 1], row=(i - 1) // 3 + 1, col=(i - 1) % 3 + 1)

            fig.update_layout(
                height=600,
                width=1000,
                title_text="Model Performance Comparison",
                showlegend=False,
                title_font=dict(family="Inter", size=18, color="#F5F5F5"),
                paper_bgcolor="#2A2A2A",
                plot_bgcolor="#2A2A2A",
                font=dict(color="#F5F5F5")
            )
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.plotly_chart(fig)
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.warning("No metrics available to display.")

        # Detailed performance for each dataset
        for dataset_name, data in saved_data.items():
            st.markdown(f"""
            <div class="card">
                <h3>{dataset_name} Model Performance</h3>
            """, unsafe_allow_html=True)
            col1, col2 = st.columns([1, 2])

            with col1:
                st.markdown("""
                <h3>Performance Metrics</h3>
                """, unsafe_allow_html=True)
                metrics = data['metrics']
                st.markdown(f"""
                <p><b>Accuracy</b>: {metrics['accuracy']:.4f}</p>
                <p><b>Precision</b>: {metrics['precision']:.4f}</p>
                <p><b>Recall</b>: {metrics['recall']:.4f}</p>
                <p><b>F1-Score</b>: {metrics['f1_score']:.4f}</p>
                <p><b>ROC-AUC</b>: {metrics['roc_auc']:.4f}</p>
                """, unsafe_allow_html=True)

            with col2:
                st.plotly_chart(plot_feature_importance(
                    list(data['feature_importance'].keys()),
                    list(data['feature_importance'].values()),
                    dataset_name
                ))
            st.markdown('</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()

