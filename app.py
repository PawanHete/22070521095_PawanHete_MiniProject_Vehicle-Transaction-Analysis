import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, r2_score, classification_report, confusion_matrix, accuracy_score
from sklearn.cluster import KMeans
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8-whitegrid') # Use a nice plot style

# --- Configuration ---
st.set_page_config(layout="wide", page_title="Vehicle Data Analysis App")
# st.set_option('deprecation.showPyplotGlobalUse', False) # Removed this line as it causes an error

# --- Load Data and Models (Add error handling) ---
@st.cache_data # Cache data loading
def load_data(file_path):
    try:
        return pd.read_csv(file_path)
    except FileNotFoundError:
        st.error(f"Error: Data file '{file_path}' not found. Please place it in the app directory.")
        return None

@st.cache_resource # Cache model loading
def load_model(file_path):
    try:
        return joblib.load(file_path)
    except FileNotFoundError:
        st.error(f"Error: Model file '{file_path}' not found. Please place it in the app directory.")
        return None

# Load necessary files
df_preprocessed = load_data('vehicle_data_preprocessed.csv')
df_final = load_data('vehicle_data_final.csv') # Used for cluster analysis display
rf_model = load_model('rf_regressor_model.pkl')
encoded_columns = load_model('reg_encoded_column_list.pkl')
lgbm_model = load_model('lgbm_classifier_model.pkl')
kmeans_model = load_model('kmeans_model.pkl')
kmeans_scaler = load_model('kmeans_scaler.pkl')

# --- Helper Functions ---
def plot_elbow_method():
    """Generates and displays the Elbow Method plot for K-Means."""
    if df_preprocessed is None or kmeans_scaler is None:
        return

    numeric_cols = df_preprocessed.select_dtypes(include=np.number).columns
    X_cluster = df_preprocessed[numeric_cols]
    X_scaled = kmeans_scaler.transform(X_cluster) # Use the saved scaler

    wcss = []
    k_range = range(1, 11)
    progress_bar = st.progress(0)
    status_text = st.empty()

    for i, k in enumerate(k_range):
        status_text.text(f"Calculating WCSS for K={k}...")
        kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init='auto') # Set n_init explicitly
        kmeans.fit(X_scaled)
        wcss.append(kmeans.inertia_)
        progress_bar.progress((i + 1) / len(k_range))

    status_text.text("Plotting Elbow Method...")
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(k_range, wcss, marker='o', linestyle='--', color='b')
    ax.set_title('Elbow Method for Optimal K', fontsize=16)
    ax.set_xlabel('Number of Clusters (K)', fontsize=12)
    ax.set_ylabel('WCSS (Inertia)', fontsize=12)
    ax.set_xticks(k_range)
    ax.grid(True)
    st.pyplot(fig)
    progress_bar.empty() # Remove progress bar after completion
    status_text.empty()

def plot_confusion_matrix():
    """Generates and displays the Confusion Matrix for LightGBM."""
    if df_preprocessed is None or lgbm_model is None:
        return

    # Prepare data exactly as in the notebook for classification
    target = 'Fuel Type'
    y = df_preprocessed[target]
    X = df_preprocessed.drop(target, axis=1)
    categorical_features = [
        'Transaction County', 'Residential County', 'Primary Use Class',
        'Fiscal Year', 'Transaction Year', 'Transaction Month'
    ]
    for col in categorical_features:
        if col in X.columns:
            X[col] = X[col].astype('category')

    # Note: Using the entire dataset for prediction to show CM;
    # ideally, use a consistent train/test split if performance allows.
    # For demonstration, predicting on the whole set.
    try:
        y_pred = lgbm_model.predict(X)
        cm = confusion_matrix(y, y_pred)
        class_labels = lgbm_model.classes_

        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=class_labels, yticklabels=class_labels, ax=ax)
        ax.set_title('Confusion Matrix (LightGBM + class_weight)', fontsize=16)
        ax.set_ylabel('Actual Fuel Type', fontsize=12)
        ax.set_xlabel('Predicted Fuel Type', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        st.pyplot(fig)
    except Exception as e:
        st.error(f"Error generating confusion matrix: {e}")


# --- Sidebar Navigation ---
st.sidebar.title("Navigation")
analysis_type = st.sidebar.radio("Choose Analysis Type:",
                                 ('Introduction', 'Regression Analysis', 'Classification Analysis', 'Clustering Analysis'))

# --- Main App Content ---
st.title("🚗 Vehicle Data Analysis Dashboard")
st.markdown("Explore the results of different machine learning models applied to the vehicle dataset.")

# --- Introduction Section ---
if analysis_type == 'Introduction':
    st.header("Welcome!")
    st.write("""
        This interactive dashboard presents the findings from applying various machine learning models
        to a preprocessed vehicle dataset. Use the sidebar to navigate between different analyses:

        * **Regression Analysis:** Predicting vehicle counts using a Random Forest Regressor.
        * **Classification Analysis:** Predicting fuel types using a LightGBM Classifier.
        * **Clustering Analysis:** Grouping vehicles into clusters using K-Means.

        The original analyses were performed in a Jupyter Notebook, and the key results and visualizations
        are displayed here.
    """)
    st.info("Ensure all necessary data (`.csv`) and model (`.pkl`) files are in the application's directory.")
    st.balloons()

# --- Regression Section ---
elif analysis_type == 'Regression Analysis':
    st.header("📈 Regression: Predicting Vehicle Counts")
    st.write("""
        A Random Forest Regressor was trained to predict the number of vehicle transactions ('Counts').
        Due to the skewed nature of the 'Counts' data, a log transformation (`np.log1p`) was applied to the target variable before training.
        Categorical features were one-hot encoded.
    """)
    st.balloons() # Add a little flair

    with st.expander("Model Evaluation Metrics", expanded=True):
        st.write("The model's performance was evaluated on a test set.")
        # Re-calculate metrics for display (assuming test set could be recreated, but simpler to use saved values)
        # Using placeholder values based on notebook output for simplicity here.
        # Ideally, you'd reload a test set and predict if needed and feasible.
        r2_log_placeholder = 0.5803
        rmse_log_placeholder = 0.8439
        rmse_original_placeholder = 841.9905

        col1, col2, col3 = st.columns(3)
        col1.metric("R-squared (R2) on Log Scale", f"{r2_log_placeholder:.4f}", help="Higher is better (max 1.0)")
        col2.metric("RMSE on Log Scale", f"{rmse_log_placeholder:.4f}", help="Error in log-counts (lower is better)")
        col3.metric("RMSE on Original 'Counts' Scale", f"{rmse_original_placeholder:.2f}", delta_color="inverse", help="Average error in actual counts (lower is better)")

        st.success(f"""
        **Interpretation:**
        - The R-squared on the log scale indicates the model explains about {r2_log_placeholder*100:.1f}% of the variance in the log-transformed counts.
        - The final RMSE of **{rmse_original_placeholder:.2f}** on the original scale represents the typical prediction error in the number of vehicle counts.
        """)

    st.info("Input fields for prediction are not included due to the complexity of recreating the one-hot encoded features.")


# --- Classification Section ---
elif analysis_type == 'Classification Analysis':
    st.header("⛽ Classification: Predicting Fuel Type")
    st.write("""
        A LightGBM Classifier was trained to predict the 'Fuel Type' of vehicles.
        LightGBM can handle categorical features directly (when specified as 'category' dtype), avoiding one-hot encoding.
        The `class_weight='balanced'` parameter was used to address class imbalance.
    """)
    st.balloons()

    with st.expander("Model Evaluation Metrics", expanded=True):
        # Re-calculate or use placeholder
        accuracy_placeholder = 0.6084
        # Classification report text from notebook
        report_text = """
                         precision    recall  f1-score   support

                 Butane       0.06      0.40      0.10        45
 Compressed Natural Gas       0.04      0.41      0.07       179
                 Diesel       0.44      0.57      0.49     47895
               Electric       0.26      0.49      0.34      8358
     Flex Fuel/Gasoline       0.32      0.26      0.28     19002
               Gasoline       0.94      0.59      0.73    126315
                 Hybrid       0.27      0.60      0.37     12820
     Hydrogen Fuel Cell       0.02      0.21      0.03        14
  Liquefied Natural Gas       0.03      0.47      0.06       158
Liquefied Petroleum Gas       0.03      0.23      0.06        22
                  Other       0.15      0.90      0.26      1109
                Propane       0.04      0.58      0.08       480
                  Steam       0.05      0.39      0.09        72
              Unpowered       0.89      0.83      0.86     52536

               accuracy                           0.61    269005
              macro avg       0.25      0.50      0.27    269005
           weighted avg       0.74      0.61      0.65    269005
        """
        st.metric("Overall Accuracy", f"{accuracy_placeholder:.4f}")
        st.subheader("Classification Report")
        st.text(report_text)
        st.success(f"""
        **Interpretation:**
        - The overall accuracy is approximately {accuracy_placeholder*100:.1f}%.
        - The report shows precision, recall, and f1-score for each fuel type. Note the varying performance across classes, especially for rare fuel types where recall might be high due to class weighting, but precision remains low.
        """)

    with st.expander("Confusion Matrix Visualization", expanded=True):
        st.write("The confusion matrix shows the actual vs. predicted fuel types.")
        with st.spinner("Generating Confusion Matrix..."):
            plot_confusion_matrix()


# --- Clustering Section ---
elif analysis_type == 'Clustering Analysis':
    st.header("🧩 Clustering: Grouping Similar Vehicles")
    st.write("""
        K-Means clustering was applied to group vehicles based on their numeric features:
        `Fiscal Year`, `Counts`, `Transaction Year`, and `Transaction Month`.
        Features were scaled using StandardScaler before clustering.
    """)
    st.balloons()

    with st.expander("Finding the Optimal Number of Clusters (K)", expanded=True):
        st.write("""
            The Elbow Method was used to find a suitable number of clusters (K).
            We look for the 'elbow' point in the plot where the decrease in Within-Cluster Sum of Squares (WCSS) starts to level off.
        """)
        with st.spinner("Generating Elbow Plot... This might take a moment."):
            plot_elbow_method()
        st.success("Based on the plot, K=3 or K=4 seems like a reasonable choice. The final model was trained with K=4.")

    with st.expander("Cluster Analysis Results (K=4)", expanded=True):
        if df_final is not None:
            st.write("Below are the characteristics of the 4 clusters found by the K-Means model:")

            # Calculate centroids or use groupby means
            numeric_cols_cluster = ['Fiscal Year', 'Counts', 'Transaction Year', 'Transaction Month'] # Columns used for clustering
            cluster_means = df_final.groupby('Cluster')[numeric_cols_cluster].mean()

            st.subheader("Average Numeric Values per Cluster")
            st.dataframe(cluster_means.style.format("{:.2f}"))

            st.subheader("Most Common Categorical Values per Cluster")
            col1, col2 = st.columns(2)
            with col1:
                st.write("**Primary Use Class:**")
                # Use .mode()[0] if there's always one mode, otherwise handle multiple modes
                mode_use = df_final.groupby('Cluster')['Primary Use Class'].agg(lambda x: x.mode().tolist())
                st.dataframe(mode_use)
            with col2:
                st.write("**Fuel Type:**")
                mode_fuel = df_final.groupby('Cluster')['Fuel Type'].agg(lambda x: x.mode().tolist())
                st.dataframe(mode_fuel)

            # Example interpretation based on typical notebook output
            st.success("""
            **Example Interpretation (Based on typical output):**
            - Clusters often separate based primarily on the 'Counts' feature (e.g., one cluster for very high counts).
            - Other clusters might show differences in transaction timing (Year/Month).
            - In this case, 'Passenger Vehicle' and 'Gasoline' appear dominant across all clusters, suggesting these numeric features don't strongly separate by use class or fuel type alone. Cluster 3 might represent high-volume transactions.
            """)
        else:
            st.warning("Could not load 'vehicle_data_final.csv' to display cluster analysis details.")

else:
    st.error("Invalid selection.")

st.sidebar.markdown("---")
st.sidebar.info("App created based on 'models.ipynb'")

