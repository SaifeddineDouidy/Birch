import streamlit as st
import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------
st.set_page_config(
    page_title="Credit Card Customer Segmentation",
    page_icon="💳",
    layout="wide"
)

# --------------------------------------------------
# LOAD MODEL & SCALER
# --------------------------------------------------
@st.cache_resource
def load_model():
    model = joblib.load("birch_model.joblib")
    scaler = joblib.load("scaler.joblib")
    return model, scaler

birch_model, scaler = load_model()

FEATURES = list(scaler.feature_names_in_)
N_FEATURES = len(FEATURES)

# --------------------------------------------------
# CLUSTER PROFILES (from your analysis)
# --------------------------------------------------
CLUSTER_PROFILES = {
    0: {
        "name": "Premium High-Value Customers",
        "description": "High credit limits, high transaction amounts, actively engaged",
        "characteristics": [
            "High credit limits (avg ~$20K+)",
            "High transaction amounts",
            "Multiple relationships with bank",
            "Active and engaged customers"
        ],
        "color": "#2ecc71"
    },
    1: {
        "name": "Standard Active Users",
        "description": "Moderate usage patterns with regular transactions",
        "characteristics": [
            "Moderate credit limits",
            "Regular transaction activity",
            "Balanced utilization ratio",
            "Stable banking relationship"
        ],
        "color": "#3498db"
    },
    2: {
        "name": "Low-Activity Customers",
        "description": "Lower engagement, fewer transactions",
        "characteristics": [
            "Lower transaction volumes",
            "Fewer contacts with bank",
            "Higher inactivity periods",
            "Potential churn risk"
        ],
        "color": "#e74c3c"
    },
    3: {
        "name": "High-Utilization Segment",
        "description": "High credit utilization, may need attention",
        "characteristics": [
            "High utilization ratios",
            "Moderate to high revolving balances",
            "Regular payment patterns",
            "Potential upsell opportunities"
        ],
        "color": "#f39c12"
    }
}

# Feature descriptions for better UX
FEATURE_INFO = {
    'Customer_Age': ('Age', 'Customer age in years', 18, 80, 45),
    'Dependent_count': ('Dependents', 'Number of dependents', 0, 5, 2),
    'Months_on_book': ('Tenure (months)', 'Months as customer', 12, 60, 36),
    'Total_Relationship_Count': ('Products', 'Total banking products held', 1, 6, 3),
    'Months_Inactive_12_mon': ('Inactive Months', 'Months inactive (last 12)', 0, 6, 2),
    'Contacts_Count_12_mon': ('Contact Count', 'Contacts in last 12 months', 0, 6, 2),
    'Credit_Limit': ('Credit Limit ($)', 'Total credit limit', 1000, 35000, 10000),
    'Total_Revolving_Bal': ('Revolving Balance ($)', 'Total revolving balance', 0, 3000, 1000),
    'Avg_Open_To_Buy': ('Available Credit ($)', 'Average open to buy', 0, 30000, 8000),
    'Total_Amt_Chng_Q4_Q1': ('Amount Change Q4/Q1', 'Transaction amount change ratio', 0.0, 3.0, 0.8),
    'Total_Trans_Amt': ('Total Transactions ($)', 'Total transaction amount', 500, 20000, 5000),
    'Total_Trans_Ct': ('Transaction Count', 'Total number of transactions', 10, 150, 65),
    'Total_Ct_Chng_Q4_Q1': ('Count Change Q4/Q1', 'Transaction count change ratio', 0.0, 3.0, 0.7),
    'Avg_Utilization_Ratio': ('Utilization Ratio', 'Average credit utilization', 0.0, 1.0, 0.3)
}

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------
st.sidebar.title("🎯 Navigation")
mode = st.sidebar.radio(
    "Select Mode",
    ["Single Customer Analysis", "Batch Analysis", "Model Insights"]
)

# --------------------------------------------------
# MAIN TITLE
# --------------------------------------------------
st.title("💳 Credit Card Customer Segmentation")
st.markdown("""
This AI-powered tool uses **BIRCH clustering** to segment credit card customers into 4 distinct groups 
based on their banking behavior, transaction patterns, and credit usage.
""")

# --------------------------------------------------
# MODE 1: SINGLE CUSTOMER ANALYSIS
# --------------------------------------------------
if mode == "Single Customer Analysis":
    st.header("📊 Analyze Individual Customer")
    
    st.markdown("### Customer Information")
    
    # Create a cleaner input layout with better organization
    inputs = []
    
    # Demographics
    with st.expander("👤 Demographics", expanded=True):
        col1, col2 = st.columns(2)
        for i, feature in enumerate(['Customer_Age', 'Dependent_count']):
            info = FEATURE_INFO[feature]
            with col1 if i == 0 else col2:
                value = st.slider(
                    info[0],
                    min_value=info[2],
                    max_value=info[3],
                    value=info[4],
                    help=info[1]
                )
                inputs.append(value)
    
    # Banking Relationship
    with st.expander("🏦 Banking Relationship", expanded=True):
        col1, col2, col3 = st.columns(3)
        for i, feature in enumerate(['Months_on_book', 'Total_Relationship_Count', 'Months_Inactive_12_mon', 'Contacts_Count_12_mon']):
            info = FEATURE_INFO[feature]
            col = [col1, col2, col3, col1][i]
            with col:
                value = st.slider(
                    info[0],
                    min_value=info[2],
                    max_value=info[3],
                    value=info[4],
                    help=info[1]
                )
                inputs.append(value)
    
    # Credit Information
    with st.expander("💰 Credit & Balance", expanded=True):
        col1, col2, col3 = st.columns(3)
        for i, feature in enumerate(['Credit_Limit', 'Total_Revolving_Bal', 'Avg_Open_To_Buy']):
            info = FEATURE_INFO[feature]
            col = [col1, col2, col3][i]
            with col:
                value = st.number_input(
                    info[0],
                    min_value=info[2],
                    max_value=info[3],
                    value=info[4],
                    step=500,
                    help=info[1]
                )
                inputs.append(value)
    
    # Transaction Patterns
    with st.expander("💸 Transaction Patterns", expanded=True):
        col1, col2 = st.columns(2)
        for i, feature in enumerate(['Total_Amt_Chng_Q4_Q1', 'Total_Trans_Amt', 'Total_Trans_Ct', 'Total_Ct_Chng_Q4_Q1']):
            info = FEATURE_INFO[feature]
            col = col1 if i % 2 == 0 else col2
            with col:
                if 'Chng' in feature:
                    value = st.slider(
                        info[0],
                        min_value=float(info[2]),
                        max_value=float(info[3]),
                        value=float(info[4]),
                        step=0.1,
                        help=info[1]
                    )
                else:
                    value = st.number_input(
                        info[0],
                        min_value=info[2],
                        max_value=info[3],
                        value=info[4],
                        help=info[1]
                    )
                inputs.append(value)
    
    # Utilization
    with st.expander("📈 Credit Utilization", expanded=True):
        info = FEATURE_INFO['Avg_Utilization_Ratio']
        value = st.slider(
            info[0],
            min_value=float(info[2]),
            max_value=float(info[3]),
            value=float(info[4]),
            step=0.01,
            help=info[1],
            format="%.2f"
        )
        inputs.append(value)
    
    st.markdown("---")
    
    if st.button("🔍 Analyze Customer", type="primary", use_container_width=True):
        # Build DataFrame and predict
        X_df = pd.DataFrame([inputs], columns=FEATURES)
        X_scaled = scaler.transform(X_df)
        cluster = birch_model.predict(X_scaled)[0]
        
        # Display results
        profile = CLUSTER_PROFILES[cluster]
        
        st.success(f"### ✅ Customer classified as: **{profile['name']}** (Cluster {cluster})")
        
        # Create columns for profile display
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown(f"""
            <div style='background-color: {profile['color']}22; padding: 20px; border-radius: 10px; border-left: 5px solid {profile['color']}'>
                <h4>Profile Overview</h4>
                <p>{profile['description']}</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("#### Key Characteristics:")
            for char in profile['characteristics']:
                st.markdown(f"- {char}")
        
        # Show recommendations
        st.markdown("---")
        st.markdown("### 💡 Recommended Actions")
        
        if cluster == 0:
            st.info("""
            - **Retention:** Offer premium rewards and exclusive benefits
            - **Cross-sell:** Introduce investment products or premium services
            - **Engagement:** VIP customer service and personalized offers
            """)
        elif cluster == 1:
            st.info("""
            - **Upsell:** Encourage increased usage through targeted promotions
            - **Engagement:** Regular communication about new features
            - **Loyalty:** Reward consistency with cashback or points
            """)
        elif cluster == 2:
            st.warning("""
            - **Re-engagement:** Targeted campaigns to increase activity
            - **Retention:** Special offers to prevent churn
            - **Support:** Reach out to understand low activity reasons
            """)
        else:
            st.info("""
            - **Credit Management:** Offer balance transfer options
            - **Financial Health:** Provide budgeting tools and advice
            - **Upsell:** Consider credit limit increases if appropriate
            """)

# --------------------------------------------------
# MODE 2: BATCH ANALYSIS
# --------------------------------------------------
elif mode == "Batch Analysis":
    st.header("📈 Batch Customer Analysis")
    
    tab1, tab2 = st.tabs(["Generate Synthetic Data", "Upload CSV"])
    
    with tab1:
        st.markdown("Generate random customer profiles for demonstration")
        
        n_samples = st.slider(
            "Number of customers to generate",
            min_value=10,
            max_value=500,
            value=100,
            step=10
        )
        
        if st.button("🎲 Generate & Analyze", use_container_width=True):
            # Generate synthetic data with realistic ranges
            data = np.random.uniform(low=0.0, high=1.0, size=(n_samples, N_FEATURES))
            
            # Scale to realistic ranges
            for i, feature in enumerate(FEATURES):
                info = FEATURE_INFO[feature]
                data[:, i] = data[:, i] * (info[3] - info[2]) + info[2]
            
            df = pd.DataFrame(data, columns=FEATURES)
            
            # Scale & predict
            X_scaled = scaler.transform(df)
            df["Cluster"] = birch_model.predict(X_scaled)
            df["Cluster_Name"] = df["Cluster"].map(lambda x: CLUSTER_PROFILES[x]["name"])
            
            st.success("✅ Analysis complete!")
            
            # Cluster distribution
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.markdown("#### 📊 Cluster Distribution")
                cluster_counts = df["Cluster"].value_counts().sort_index()
                
                fig, ax = plt.subplots(figsize=(8, 5))
                colors = [CLUSTER_PROFILES[i]["color"] for i in cluster_counts.index]
                bars = ax.bar(
                    [CLUSTER_PROFILES[i]["name"] for i in cluster_counts.index],
                    cluster_counts.values,
                    color=colors,
                    edgecolor='black',
                    alpha=0.8
                )
                ax.set_ylabel("Number of Customers")
                ax.set_title("Customer Distribution by Segment")
                plt.xticks(rotation=45, ha='right')
                plt.tight_layout()
                st.pyplot(fig)
            
            with col2:
                st.markdown("#### 📋 Segment Summary")
                for cluster_id in sorted(df["Cluster"].unique()):
                    count = len(df[df["Cluster"] == cluster_id])
                    pct = count / len(df) * 100
                    name = CLUSTER_PROFILES[cluster_id]["name"]
                    color = CLUSTER_PROFILES[cluster_id]["color"]
                    
                    st.markdown(f"""
                    <div style='background-color: {color}22; padding: 10px; border-radius: 5px; margin-bottom: 10px; border-left: 4px solid {color}'>
                        <strong>{name}</strong><br>
                        {count} customers ({pct:.1f}%)
                    </div>
                    """, unsafe_allow_html=True)
            
            # PCA Visualization
            st.markdown("#### 🎯 Customer Segments Visualization (PCA)")
            pca = PCA(n_components=2)
            X_pca = pca.fit_transform(X_scaled)
            
            fig, ax = plt.subplots(figsize=(12, 6))
            for cluster_id in sorted(df["Cluster"].unique()):
                mask = df["Cluster"] == cluster_id
                ax.scatter(
                    X_pca[mask, 0],
                    X_pca[mask, 1],
                    c=CLUSTER_PROFILES[cluster_id]["color"],
                    label=CLUSTER_PROFILES[cluster_id]["name"],
                    alpha=0.6,
                    s=50
                )
            ax.set_xlabel("First Principal Component")
            ax.set_ylabel("Second Principal Component")
            ax.set_title("Customer Segments in 2D Space")
            ax.legend()
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)
            
            # Sample data
            st.markdown("#### 📄 Sample Results")
            st.dataframe(df.head(20), use_container_width=True)
    
    with tab2:
        st.markdown("Upload a CSV file with customer data")
        st.info("Your CSV should contain columns matching the feature names used in training.")
        
        uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
        
        if uploaded_file is not None:
            try:
                df_upload = pd.read_csv(uploaded_file)
                
                # Check if all features are present
                missing_features = set(FEATURES) - set(df_upload.columns)
                if missing_features:
                    st.error(f"Missing required features: {missing_features}")
                else:
                    X_upload = df_upload[FEATURES]
                    X_scaled = scaler.transform(X_upload)
                    df_upload["Cluster"] = birch_model.predict(X_scaled)
                    df_upload["Cluster_Name"] = df_upload["Cluster"].map(lambda x: CLUSTER_PROFILES[x]["name"])
                    
                    st.success(f"✅ Analyzed {len(df_upload)} customers!")
                    
                    # Show distribution
                    cluster_counts = df_upload["Cluster"].value_counts().sort_index()
                    st.bar_chart(cluster_counts)
                    
                    st.dataframe(df_upload, use_container_width=True)
                    
                    # Download button
                    csv = df_upload.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Results",
                        data=csv,
                        file_name="customer_segmentation_results.csv",
                        mime="text/csv"
                    )
            except Exception as e:
                st.error(f"Error processing file: {e}")

# --------------------------------------------------
# MODE 3: MODEL INSIGHTS
# --------------------------------------------------
else:
    st.header("🔬 Model Insights & Performance")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📊 Model Information")
        st.info(f"""
        **Algorithm:** BIRCH (Balanced Iterative Reducing and Clustering using Hierarchies)
        
        **Number of Clusters:** 4
        
        **Features Used:** {N_FEATURES}
        
        **Total Subclusters:** {len(birch_model.subcluster_centers_)}
        
        **Preprocessing:** StandardScaler normalization
        """)
    
    with col2:
        st.markdown("### 🎯 Cluster Segments")
        for cluster_id, profile in CLUSTER_PROFILES.items():
            st.markdown(f"""
            <div style='background-color: {profile['color']}22; padding: 10px; border-radius: 5px; margin-bottom: 10px; border-left: 4px solid {profile['color']}'>
                <strong>Cluster {cluster_id}: {profile['name']}</strong><br>
                <small>{profile['description']}</small>
            </div>
            """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown("### 📋 Feature Importance")
    st.markdown("The model uses the following features to segment customers:")
    
    feature_df = pd.DataFrame([
        {"Feature": FEATURE_INFO[f][0], "Description": FEATURE_INFO[f][1]}
        for f in FEATURES
    ])
    st.dataframe(feature_df, use_container_width=True)
    
    st.markdown("---")
    
    st.markdown("### 💡 How BIRCH Works")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **Phase 1: CF-Tree Construction**
        - Scans data incrementally
        - Builds hierarchical cluster structure
        - Creates micro-clusters (subclusters)
        - Memory-efficient for large datasets
        """)
    
    with col2:
        st.markdown("""
        **Phase 2: Global Clustering**
        - Applies clustering to leaf nodes
        - Merges similar micro-clusters
        - Creates final customer segments
        - Produces interpretable groups
        """)
    
    st.markdown("---")
    
    st.markdown("### 🎓 Business Applications")
    
    st.markdown("""
    - **Marketing Campaigns:** Target specific segments with personalized offers
    - **Risk Management:** Identify high-risk customer groups
    - **Product Development:** Design products for different customer needs
    - **Customer Retention:** Proactive outreach to at-risk segments
    - **Resource Allocation:** Optimize support and service efforts
    """)

# --------------------------------------------------
# FOOTER
# --------------------------------------------------
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #888;'>
    <p><strong>Powered by BIRCH Clustering Algorithm</strong></p>
    <p>Scikit-learn • Streamlit • Machine Learning</p>
</div>
""", unsafe_allow_html=True)