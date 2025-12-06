import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Page configuration
st.set_page_config(
    page_title="Breast Cancer Naive Bayes Classifier",
    page_icon="🔬",
    layout="wide"
)

# Title and description
st.title("🔬 Breast Cancer Classification using Naive Bayes")
st.markdown("""
This application uses the **Gaussian Naive Bayes** algorithm to classify breast cancer tumors as 
**Malignant** or **Benign** based on various features.
""")

# Sidebar for controls
st.sidebar.header("⚙️ Configuration")

# File uploader
uploaded_file = st.sidebar.file_uploader("Upload CSV File", type=['csv'])

if uploaded_file is not None:
    # Load data
    @st.cache_data
    def load_data(file):
        return pd.read_csv(file)
    
    df = load_data(uploaded_file)
    
    # Display dataset info
    st.header("📊 Dataset Overview")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Samples", df.shape[0])
    with col2:
        st.metric("Total Features", df.shape[1])
    with col3:
        if 'diagnosis' in df.columns:
            st.metric("Malignant Cases", (df['diagnosis'] == 'M').sum())
    with col4:
        if 'diagnosis' in df.columns:
            st.metric("Benign Cases", (df['diagnosis'] == 'B').sum())
    
    # Show raw data
    with st.expander("🔍 View Raw Data"):
        st.dataframe(df.head(20), use_container_width=True)
    
    # Data preprocessing
    st.header("🔧 Data Preprocessing")
    
    # Identify target column
    target_col = st.sidebar.selectbox(
        "Select Target Column",
        options=df.columns,
        index=list(df.columns).index('diagnosis') if 'diagnosis' in df.columns else 0
    )
    
    # Prepare features and target
    X = df.drop(columns=[target_col, 'id'] if 'id' in df.columns else [target_col])
    y = df[target_col]
    
    # Encode target if necessary
    if y.dtype == 'object':
        le = LabelEncoder()
        y_encoded = le.fit_transform(y)
        target_names = le.classes_
    else:
        y_encoded = y
        target_names = np.unique(y)
    
    # Handle missing values
    X = X.fillna(X.mean())
    
    # Display preprocessing info
    col1, col2 = st.columns(2)
    with col1:
        st.info(f"✅ Features selected: {X.shape[1]}")
    with col2:
        st.info(f"✅ Target classes: {', '.join(map(str, target_names))}")
    
    # Train-test split configuration
    st.sidebar.subheader("Train-Test Split")
    test_size = st.sidebar.slider("Test Size (%)", 10, 50, 20) / 100
    random_state = st.sidebar.number_input("Random State", 0, 100, 42)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=test_size, random_state=random_state
    )
    
    st.success(f"📦 Training samples: {X_train.shape[0]} | Testing samples: {X_test.shape[0]}")
    
    # Train model
    st.header("🤖 Model Training")
    
    if st.button("🚀 Train Naive Bayes Model", type="primary"):
        with st.spinner("Training model..."):
            # Create and train model
            nb_model = GaussianNB()
            nb_model.fit(X_train, y_train)
            
            # Make predictions
            y_pred_train = nb_model.predict(X_train)
            y_pred_test = nb_model.predict(X_test)
            
            # Calculate metrics
            train_accuracy = accuracy_score(y_train, y_pred_train)
            test_accuracy = accuracy_score(y_test, y_pred_test)
            
            # Display results
            st.success("✅ Model trained successfully!")
            
            # Metrics
            st.subheader("📈 Model Performance")
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric("Training Accuracy", f"{train_accuracy:.2%}")
            with col2:
                st.metric("Testing Accuracy", f"{test_accuracy:.2%}")
            
            # Confusion Matrix
            st.subheader("🎯 Confusion Matrix")
            cm = confusion_matrix(y_test, y_pred_test)
            
            # Create confusion matrix heatmap
            fig = go.Figure(data=go.Heatmap(
                z=cm,
                x=target_names,
                y=target_names,
                colorscale='Blues',
                text=cm,
                texttemplate='%{text}',
                textfont={"size": 20},
                showscale=True
            ))
            
            fig.update_layout(
                title="Confusion Matrix",
                xaxis_title="Predicted Label",
                yaxis_title="True Label",
                height=500
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Classification Report
            st.subheader("📋 Classification Report")
            report = classification_report(y_test, y_pred_test, target_names=target_names, output_dict=True)
            report_df = pd.DataFrame(report).transpose()
            
            st.dataframe(report_df.style.background_gradient(cmap='RdYlGn'), use_container_width=True)
            
            # Feature importance (using class probabilities)
            st.subheader("📊 Class Distribution Visualization")
            
            # Create distribution plots
            fig = make_subplots(
                rows=1, cols=2,
                subplot_titles=("Actual Distribution", "Predicted Distribution")
            )
            
            # Actual distribution
            actual_counts = pd.Series(y_test).value_counts()
            fig.add_trace(
                go.Bar(x=[target_names[i] for i in actual_counts.index], 
                       y=actual_counts.values, 
                       name="Actual",
                       marker_color='lightblue'),
                row=1, col=1
            )
            
            # Predicted distribution
            pred_counts = pd.Series(y_pred_test).value_counts()
            fig.add_trace(
                go.Bar(x=[target_names[i] for i in pred_counts.index], 
                       y=pred_counts.values, 
                       name="Predicted",
                       marker_color='lightcoral'),
                row=1, col=2
            )
            
            fig.update_layout(height=400, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
            
            # Prediction probabilities
            st.subheader("🎲 Prediction Probabilities")
            y_proba = nb_model.predict_proba(X_test)
            
            # Show sample predictions
            sample_size = min(10, len(X_test))
            sample_df = pd.DataFrame({
                'Actual': [target_names[i] for i in y_test[:sample_size]],
                'Predicted': [target_names[i] for i in y_pred_test[:sample_size]],
                f'Prob_{target_names[0]}': y_proba[:sample_size, 0],
                f'Prob_{target_names[1]}': y_proba[:sample_size, 1]
            })
            
            st.dataframe(sample_df.style.highlight_max(axis=1, subset=[f'Prob_{target_names[0]}', f'Prob_{target_names[1]}']), 
                        use_container_width=True)
            
            # Store model in session state for prediction
            st.session_state['model'] = nb_model
            st.session_state['feature_names'] = X.columns.tolist()
            st.session_state['target_names'] = target_names
    
    # Single prediction section
    if 'model' in st.session_state:
        st.header("🔮 Make Predictions")
        st.markdown("Enter feature values to predict tumor classification:")
        
        with st.form("prediction_form"):
            cols = st.columns(3)
            input_values = []
            
            for idx, feature in enumerate(st.session_state['feature_names']):
                col_idx = idx % 3
                with cols[col_idx]:
                    value = st.number_input(
                        feature,
                        value=float(X[feature].mean()),
                        format="%.4f",
                        key=f"input_{feature}"
                    )
                    input_values.append(value)
            
            submitted = st.form_submit_button("🔍 Predict", type="primary")
            
            if submitted:
                input_array = np.array(input_values).reshape(1, -1)
                prediction = st.session_state['model'].predict(input_array)[0]
                probability = st.session_state['model'].predict_proba(input_array)[0]
                
                st.subheader("Prediction Result")
                
                result_col1, result_col2 = st.columns(2)
                
                with result_col1:
                    pred_class = st.session_state['target_names'][prediction]
                    if pred_class == 'M' or pred_class == 'Malignant':
                        st.error(f"⚠️ Predicted Class: **{pred_class}**")
                    else:
                        st.success(f"✅ Predicted Class: **{pred_class}**")
                
                with result_col2:
                    max_prob = probability[prediction]
                    st.metric("Confidence", f"{max_prob:.2%}")
                
                # Probability bar chart
                prob_df = pd.DataFrame({
                    'Class': st.session_state['target_names'],
                    'Probability': probability
                })
                
                fig = px.bar(prob_df, x='Class', y='Probability', 
                            color='Probability',
                            color_continuous_scale='RdYlGn',
                            title='Class Probabilities')
                fig.update_layout(height=300)
                st.plotly_chart(fig, use_container_width=True)

else:
    st.info("👈 Please upload a CSV file to begin analysis")
    st.markdown("""
    ### Expected CSV Format:
    - Should contain a 'diagnosis' column (or similar) for the target variable
    - Multiple feature columns with numerical values
    - Optional 'id' column (will be excluded from training)
    
    ### Example features:
    - radius_mean, texture_mean, perimeter_mean, area_mean
    - smoothness_mean, compactness_mean, concavity_mean
    - And more...
    """)

# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("### About")
st.sidebar.info("""
**Gaussian Naive Bayes** is a probabilistic classifier based on Bayes' theorem. 
It assumes features follow a normal distribution and are independent of each other.
""")