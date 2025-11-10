import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import time
import random

# Page configuration
st.set_page_config(
    page_title="Risk Management Platform",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f2937;
        margin-bottom: 1rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .stat-value {
        font-size: 2rem;
        font-weight: bold;
        margin: 0.5rem 0;
    }
    .stat-label {
        font-size: 0.9rem;
        opacity: 0.9;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 20px;
        background-color: #f3f4f6;
        border-radius: 8px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #3b82f6;
        color: white;
    }
    .asset-card {
        border: 1px solid #e5e7eb;
        border-radius: 8px;
        padding: 1rem;
        margin: 0.5rem 0;
        background: white;
    }
    .status-active {
        color: #10b981;
        font-weight: bold;
    }
    .status-running {
        color: #3b82f6;
        font-weight: bold;
    }
    .status-failed {
        color: #ef4444;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state for real-time metrics
if 'tps' not in st.session_state:
    st.session_state.tps = 1250
    st.session_state.fraud_rate = 4.2
    st.session_state.latency = 23
    st.session_state.last_update = time.time()

# Update metrics periodically
current_time = time.time()
if current_time - st.session_state.last_update > 2:
    st.session_state.tps = max(800, min(2000, st.session_state.tps + random.uniform(-100, 100)))
    st.session_state.fraud_rate = max(2, min(8, st.session_state.fraud_rate + random.uniform(-0.3, 0.3)))
    st.session_state.latency = max(15, min(50, st.session_state.latency + random.uniform(-3, 3)))
    st.session_state.last_update = current_time

# Simulated Data
@st.cache_data
def load_catalog_data():
    return pd.DataFrame([
        {
            'id': 'ds_001',
            'name': 'seller_kyc_events',
            'type': 'Dataset',
            'schema': 'iceberg.raw',
            'owner': 'Risk Data Ops',
            'records': 125000,
            'size': '2.3 GB',
            'quality': 98.5,
            'status': 'active',
            'last_updated': '2 hours ago',
            'tags': 'kyc, compliance, sellers'
        },
        {
            'id': 'ds_002',
            'name': 'transaction_events',
            'type': 'Dataset',
            'schema': 'kafka.transactions',
            'owner': 'Risk Data Ops',
            'records': 2500000,
            'size': '45 GB',
            'quality': 99.2,
            'status': 'active',
            'last_updated': '15 seconds ago',
            'tags': 'fraud, transactions, real-time'
        },
        {
            'id': 'ds_003',
            'name': 'odr_metrics',
            'type': 'Dataset',
            'schema': 'pinot.performance',
            'owner': 'Performance Analytics',
            'records': 450000,
            'size': '8.7 GB',
            'quality': 97.8,
            'status': 'active',
            'last_updated': '1 hour ago',
            'tags': 'quality, odr, sellers'
        },
        {
            'id': 'fs_001',
            'name': 'device_velocity',
            'type': 'Feature',
            'schema': 'featurestore.fraud',
            'owner': 'ML Feature Eng',
            'records': None,
            'size': 'N/A',
            'quality': 99.5,
            'status': 'active',
            'last_updated': '5 minutes ago',
            'tags': 'fraud, velocity, real-time'
        },
        {
            'id': 'fs_002',
            'name': 'seller_reputation_score',
            'type': 'Feature',
            'schema': 'featurestore.sellers',
            'owner': 'ML Feature Eng',
            'records': None,
            'size': 'N/A',
            'quality': 98.2,
            'status': 'active',
            'last_updated': '1 hour ago',
            'tags': 'sellers, reputation, composite'
        }
    ])

@st.cache_data
def load_model_data():
    return pd.DataFrame([
        {
            'name': 'fraud_detection_v3',
            'version': 'v3.1.0',
            'type': 'GradientBoostingClassifier',
            'status': 'production',
            'accuracy': 0.96,
            'roc_auc': 0.98,
            'predictions_today': 1254890,
            'avg_latency': 23,
            'trained_at': '2025-10-15',
            'deployed_at': '2025-10-20'
        },
        {
            'name': 'kyc_anomaly_v1',
            'version': 'v1.2.3',
            'type': 'RandomForestClassifier',
            'status': 'production',
            'accuracy': 0.94,
            'roc_auc': 0.96,
            'predictions_today': 5240,
            'avg_latency': 18,
            'trained_at': '2025-09-20',
            'deployed_at': '2025-09-25'
        },
        {
            'name': 'counterfeit_detector_v3',
            'version': 'v3.2.0',
            'type': 'GradientBoostingClassifier',
            'status': 'production',
            'accuracy': 0.89,
            'roc_auc': 0.93,
            'predictions_today': 8950,
            'avg_latency': 31,
            'trained_at': '2025-11-01',
            'deployed_at': '2025-11-05'
        },
        {
            'name': 'churn_predictor_v2',
            'version': 'v2.1.0',
            'type': 'GradientBoostingClassifier',
            'status': 'staging',
            'accuracy': 0.85,
            'roc_auc': 0.91,
            'predictions_today': 0,
            'avg_latency': None,
            'trained_at': '2025-11-05',
            'deployed_at': None
        }
    ])

@st.cache_data
def load_pipeline_data():
    return pd.DataFrame([
        {
            'name': 'KYC Feature Pipeline',
            'type': 'batch',
            'status': 'running',
            'progress': 67,
            'schedule': 'Daily (0 0 * * *)',
            'success_rate': 99.2,
            'records': 5240,
            'duration': '8 min',
            'last_run': '5 min ago'
        },
        {
            'name': 'Fraud Detection Pipeline',
            'type': 'streaming',
            'status': 'success',
            'progress': 100,
            'schedule': 'Continuous',
            'success_rate': 99.8,
            'records': 1254890,
            'duration': '12 min',
            'last_run': '15 min ago'
        },
        {
            'name': 'ODR Aggregation',
            'type': 'batch',
            'status': 'success',
            'progress': 100,
            'schedule': 'Hourly (0 * * * *)',
            'success_rate': 98.5,
            'records': 450000,
            'duration': '25 min',
            'last_run': '1 hour ago'
        },
        {
            'name': 'ML Model Training - Fraud',
            'type': 'scheduled',
            'status': 'queued',
            'progress': 0,
            'schedule': 'Weekly (Sun)',
            'success_rate': 95.0,
            'records': 0,
            'duration': 'N/A',
            'last_run': '2 days ago'
        }
    ])

@st.cache_data
def load_rule_data():
    return pd.DataFrame([
        {
            'id': 'R001',
            'name': 'HIGH_RISK_FRAUD_BLOCK',
            'category': 'Fraud Prevention',
            'priority': 'critical',
            'status': 'active',
            'triggers_today': 247,
            'effectiveness': 0.96,
            'false_positive': 0.023
        },
        {
            'id': 'R002',
            'name': 'KYC_VERIFICATION_REQUIRED',
            'category': 'Compliance',
            'priority': 'high',
            'status': 'active',
            'triggers_today': 42,
            'effectiveness': 0.91,
            'false_positive': 0.067
        },
        {
            'id': 'R003',
            'name': 'PROHIBITED_CONTENT_SUSPEND',
            'category': 'Policy Enforcement',
            'priority': 'critical',
            'status': 'active',
            'triggers_today': 18,
            'effectiveness': 0.98,
            'false_positive': 0.012
        },
        {
            'id': 'R004',
            'name': 'ODR_SELLER_WARNING',
            'category': 'Quality Control',
            'priority': 'medium',
            'status': 'active',
            'triggers_today': 156,
            'effectiveness': 0.78,
            'false_positive': 0.089
        }
    ])

@st.cache_data
def load_taxonomy_data():
    return {
        'Financial Risk': {
            'subcategories': ['Payment Fraud', 'Account Takeover', 'Money Laundering'],
            'controls': 8,
            'effectiveness': 0.94
        },
        'Identity & Compliance': {
            'subcategories': ['KYC Fraud', 'Sanctions Screening'],
            'controls': 6,
            'effectiveness': 0.91
        },
        'Product & Content': {
            'subcategories': ['Prohibited Content', 'Counterfeit Goods', 'Quality Issues'],
            'controls': 7,
            'effectiveness': 0.88
        },
        'Seller Risk': {
            'subcategories': ['Seller Churn', 'Seller Misconduct'],
            'controls': 4,
            'effectiveness': 0.85
        },
        'Operational Risk': {
            'subcategories': ['System Downtime', 'Data Quality'],
            'controls': 3,
            'effectiveness': 0.96
        }
    }

# Header
st.markdown('<div class="main-header">🛡️ Risk Management Platform</div>', unsafe_allow_html=True)
st.markdown("**Complete Data, ML & Governance Platform**")

# Sidebar
with st.sidebar:
    st.image("https://via.placeholder.com/150x50/667eea/ffffff?text=Risk+Platform", use_column_width=True)
    st.markdown("---")
    
    st.markdown("### 📊 Real-time Metrics")
    st.metric("TPS", f"{st.session_state.tps:.0f}", f"{random.uniform(-10, 10):.1f}")
    st.metric("Fraud Rate", f"{st.session_state.fraud_rate:.1f}%", f"{random.uniform(-0.2, 0.2):.1f}%")
    st.metric("Latency", f"{st.session_state.latency:.0f}ms", f"{random.uniform(-2, 2):.0f}ms")
    
    st.markdown("---")
    st.markdown("### ⚙️ System Status")
    st.success("✅ All Systems Operational")
    st.info(f"Last Update: {datetime.now().strftime('%H:%M:%S')}")
    
    if st.button("🔄 Refresh Data"):
        st.cache_data.clear()
        st.rerun()

# Main Tabs
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "📊 Overview",
    "📁 Data Catalog",
    "🤖 Model Registry",
    "⚙️ Pipelines",
    "🎯 Rule Engine",
    "🔗 Data Lineage",
    "📚 Risk Taxonomy"
])

# TAB 1: OVERVIEW
with tab1:
    st.markdown("### Platform Overview")
    
    # Key Metrics
    col1, col2, col3, col4, col5, col6 = st.columns(6)
    
    with col1:
        st.metric("Datasets", "24", "+3 this week")
    with col2:
        st.metric("Models", "3", "All active")
    with col3:
        st.metric("Pipelines", "3", "Running")
    with col4:
        st.metric("Rules", "5", "Active")
    with col5:
        st.metric("Features", "47", "92% healthy")
    with col6:
        st.metric("Avg Quality", "98%", "+1.2%")
    
    st.markdown("---")
    
    # Charts
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Pipeline Executions (24h)")
        pipeline_data = pd.DataFrame({
            'Time': ['00:00', '04:00', '08:00', '12:00', '16:00', '20:00', '24:00'],
            'Runs': [12, 8, 24, 35, 28, 18, 15]
        })
        fig = px.area(pipeline_data, x='Time', y='Runs', 
                     color_discrete_sequence=['#3b82f6'])
        fig.update_layout(height=300, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("#### Model Performance")
        model_perf = pd.DataFrame({
            'Model': ['Fraud v3', 'KYC v1', 'Counterfeit v3', 'Churn v2'],
            'Accuracy': [0.96, 0.94, 0.89, 0.85]
        })
        fig = px.bar(model_perf, x='Model', y='Accuracy',
                    color_discrete_sequence=['#10b981'])
        fig.update_layout(height=300, yaxis_range=[0.8, 1.0])
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # Recent Activity
    st.markdown("#### Recent Activity")
    activities = [
        {"icon": "🤖", "text": "fraud_detection_v3 deployed to production", "time": "5 min ago", "color": "#8b5cf6"},
        {"icon": "⚙️", "text": "KYC Feature Pipeline completed successfully", "time": "15 min ago", "color": "#10b981"},
        {"icon": "🎯", "text": "R001_HIGH_RISK_FRAUD_BLOCK triggered 247 times", "time": "1 hour ago", "color": "#ef4444"},
        {"icon": "📊", "text": "transaction_events ingested 1.2M records", "time": "2 hours ago", "color": "#3b82f6"}
    ]
    
    for activity in activities:
        col1, col2, col3 = st.columns([1, 10, 2])
        with col1:
            st.markdown(f"<span style='font-size:24px'>{activity['icon']}</span>", unsafe_allow_html=True)
        with col2:
            st.markdown(f"**{activity['text']}**")
        with col3:
            st.markdown(f"<small style='color:#6b7280'>{activity['time']}</small>", unsafe_allow_html=True)
        st.markdown("---")

# TAB 2: DATA CATALOG
with tab2:
    st.markdown("### Data Catalog")
    
    # Search and Filter
    col1, col2, col3 = st.columns([3, 1, 1])
    with col1:
        search_query = st.text_input("🔍 Search datasets, features, models...", "")
    with col2:
        filter_type = st.selectbox("Type", ["All Types", "Dataset", "Feature"])
    with col3:
        filter_status = st.selectbox("Status", ["All Status", "Active", "Inactive"])
    
    # Load and filter data
    catalog_df = load_catalog_data()
    
    if search_query:
        catalog_df = catalog_df[catalog_df['name'].str.contains(search_query, case=False) |
                               catalog_df['tags'].str.contains(search_query, case=False)]
    
    if filter_type != "All Types":
        catalog_df = catalog_df[catalog_df['type'] == filter_type]
    
    st.markdown(f"**Found {len(catalog_df)} assets**")
    st.markdown("---")
    
    # Display assets
    for idx, row in catalog_df.iterrows():
        with st.expander(f"{'📊' if row['type'] == 'Dataset' else '⚡'} **{row['name']}** ({row['type']})", expanded=False):
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown(f"**Schema:** {row['schema']}")
                st.markdown(f"**Owner:** {row['owner']}")
                st.markdown(f"**Status:** :green[{row['status']}]")
            
            with col2:
                if pd.notna(row['records']):
                    st.markdown(f"**Records:** {row['records']:,}")
                st.markdown(f"**Size:** {row['size']}")
                st.markdown(f"**Quality:** {row['quality']}%")
            
            with col3:
                st.markdown(f"**Last Updated:** {row['last_updated']}")
                tags = row['tags'].split(', ')
                st.markdown("**Tags:**")
                for tag in tags:
                    st.markdown(f"`{tag}`", unsafe_allow_html=True)
            
            # Quality gauge
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=row['quality'],
                domain={'x': [0, 1], 'y': [0, 1]},
                gauge={
                    'axis': {'range': [None, 100]},
                    'bar': {'color': "#10b981" if row['quality'] > 95 else "#f59e0b"},
                    'steps': [
                        {'range': [0, 90], 'color': "#fee2e2"},
                        {'range': [90, 95], 'color': "#fef3c7"},
                        {'range': [95, 100], 'color': "#d1fae5"}
                    ]
                },
                title={'text': "Data Quality Score"}
            ))
            fig.update_layout(height=200)
            st.plotly_chart(fig, use_container_width=True)

# TAB 3: MODEL REGISTRY
with tab3:
    st.markdown("### Model Registry")
    
    model_df = load_model_data()
    
    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Models", len(model_df))
    with col2:
        st.metric("In Production", len(model_df[model_df['status'] == 'production']))
    with col3:
        st.metric("Avg Accuracy", f"{model_df['accuracy'].mean():.1%}")
    with col4:
        st.metric("Total Predictions Today", f"{model_df['predictions_today'].sum():,}")
    
    st.markdown("---")
    
    # Display models
    for idx, row in model_df.iterrows():
        status_color = "green" if row['status'] == 'production' else "orange"
        
        with st.expander(f"🤖 **{row['name']}** ({row['version']})", expanded=idx == 0):
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown(f"**Type:** {row['type']}")
                st.markdown(f"**Status:** :{status_color}[{row['status']}]")
                st.markdown(f"**Trained:** {row['trained_at']}")
                if pd.notna(row['deployed_at']):
                    st.markdown(f"**Deployed:** {row['deployed_at']}")
            
            with col2:
                st.metric("Accuracy", f"{row['accuracy']:.1%}")
                st.metric("ROC-AUC", f"{row['roc_auc']:.1%}")
                if pd.notna(row['avg_latency']):
                    st.metric("Avg Latency", f"{row['avg_latency']:.0f}ms")
            
            with col3:
                st.metric("Predictions Today", f"{row['predictions_today']:,}" if row['predictions_today'] > 0 else "N/A")
            
            # Performance metrics chart
            metrics_data = pd.DataFrame({
                'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score'],
                'Score': [row['accuracy'], row['accuracy'] - 0.02, row['accuracy'] - 0.03, row['accuracy'] - 0.025]
            })
            
            fig = px.bar(metrics_data, x='Metric', y='Score',
                        color_discrete_sequence=['#8b5cf6'])
            fig.update_layout(height=250, yaxis_range=[0.8, 1.0], showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

# TAB 4: PIPELINES
with tab4:
    st.markdown("### Data Pipelines")
    
    pipeline_df = load_pipeline_data()
    
    # Summary
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Pipelines", len(pipeline_df))
    with col2:
        running = len(pipeline_df[pipeline_df['status'] == 'running'])
        st.metric("Running", running)
    with col3:
        st.metric("Avg Success Rate", f"{pipeline_df['success_rate'].mean():.1f}%")
    with col4:
        st.metric("Total Records", f"{pipeline_df['records'].sum():,}")
    
    st.markdown("---")
    
    # Display pipelines
    for idx, row in pipeline_df.iterrows():
        status_emoji = {
            'running': '🔄',
            'success': '✅',
            'failed': '❌',
            'queued': '⏳'
        }
        
        status_color = {
            'running': 'blue',
            'success': 'green',
            'failed': 'red',
            'queued': 'orange'
        }
        
        with st.expander(f"{status_emoji.get(row['status'], '⚙️')} **{row['name']}**", expanded=row['status'] == 'running'):
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown(f"**Type:** {row['type']}")
                st.markdown(f"**Status:** :{status_color[row['status']]}[{row['status']}]")
                st.markdown(f"**Schedule:** {row['schedule']}")
            
            with col2:
                st.metric("Success Rate", f"{row['success_rate']:.1f}%")
                st.metric("Duration", row['duration'])
                st.metric("Records", f"{row['records']:,}")
            
            with col3:
                st.markdown(f"**Last Run:** {row['last_run']}")
            
            # Progress bar
            if row['status'] == 'running':
                st.progress(row['progress'] / 100)
                st.markdown(f"**Progress:** {row['progress']}%")
            
            # Execution history
            history_data = pd.DataFrame({
                'Date': pd.date_range(end=datetime.now(), periods=10, freq='D'),
                'Success': np.random.choice([True, False], 10, p=[0.95, 0.05])
            })
            
            fig = px.scatter(history_data, x='Date', y='Success',
                           color='Success',
                           color_discrete_map={True: '#10b981', False: '#ef4444'})
            fig.update_layout(height=200, showlegend=False)
            fig.update_yaxes(tickvals=[0, 1], ticktext=['Failed', 'Success'])
            st.plotly_chart(fig, use_container_width=True)

# TAB 5: RULE ENGINE
with tab5:
    st.markdown("### Rule Engine")
    
    rule_df = load_rule_data()
    
    # Summary
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Active Rules", len(rule_df))
    with col2:
        st.metric("Total Triggers Today", f"{rule_df['triggers_today'].sum()}")
    with col3:
        st.metric("Avg Effectiveness", f"{rule_df['effectiveness'].mean():.1%}")
    with col4:
        st.metric("Avg False Positive", f"{rule_df['false_positive'].mean():.1%}")
    
    st.markdown("---")
    
    # Display rules
    for idx, row in rule_df.iterrows():
        priority_color = {
            'critical': 'red',
            'high': 'orange',
            'medium': 'blue',
            'low': 'green'
        }
        
        with st.expander(f"🎯 **{row['id']}: {row['name']}**", expanded=False):
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown(f"**Category:** {row['category']}")
                st.markdown(f"**Priority:** :{priority_color[row['priority']]}[{row['priority']}]")
                st.markdown(f"**Status:** :green[{row['status']}]")
            
            with col2:
                st.metric("Triggers Today", row['triggers_today'])
                st.metric("Effectiveness", f"{row['effectiveness']:.1%}")
            
            with col3:
                st.metric("False Positive Rate", f"{row['false_positive']:.1%}")
            
            # Rule condition
            st.markdown("**Condition:**")
            st.code(f"IF fraud_score > 0.9 AND device_velocity > 10\nTHEN BLOCK_TRANSACTION", language="python")
            
            # Effectiveness trend
            trend_data = pd.DataFrame({
                'Date': pd.date_range(end=datetime.now(), periods=30, freq='D'),
                'Effectiveness': row['effectiveness'] + np.random.uniform(-0.05, 0.05, 30)
            })
            
            fig = px.line(trend_data, x='Date', y='Effectiveness',
                         color_discrete_sequence=['#8b5cf6'])
            fig.update_layout(height=200, yaxis_range=[0.8, 1.0])
            st.plotly_chart(fig, use_container_width=True)

# TAB 6: DATA LINEAGE
with tab6:
    st.markdown("### Data Lineage: Fraud Detection Flow")
    
    st.info("📊 Complete traceability from source to decision")
    
    # Lineage visualization using columns
    lineage_levels = [
        {"label": "Source", "items": ["kafka.transactions"], "color": "#3b82f6"},
        {"label": "Dataset", "items": ["txn_events_curated"], "color": "#3b82f6"},
        {"label": "Features", "items": ["device_velocity", "ip_reputation", "device_fingerprint"], "color": "#f59e0b"},
        {"label": "Model", "items": ["fraud_detector_v3"], "color": "#8b5cf6"},
        {"label": "Rule", "items": ["R001_FRAUD_BLOCK"], "color": "#10b981"},
        {"label": "Output", "items": ["Decision API"], "color": "#6b7280"}
    ]
    
    for level in lineage_levels:
        st.markdown(f"### {level['label']}")
        cols = st.columns(len(level['items']))
        for idx, item in enumerate(level['items']):
            with cols[idx]:
                st.markdown(
                    f"<div style='background-color:{level['color']};color:white;padding:1rem;border-radius:8px;text-align:center;font-weight:bold'>{item}</div>",
                    unsafe_allow_html=True
                )
        
        if level['label'] != "Output":
            st.markdown("<div style='text-align:center;font-size:2rem'>⬇️</div>", unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Lineage insights
    st.markdown("#### Lineage Insights")
    col1, col2 = st.columns(2)
    
    with col1:
        st.success("✅ Complete traceability from source to decision")
        st.success("✅ Impact analysis for upstream/downstream changes")
    
    with col2:
        st.success("✅ Feature importance tracking for explainability")
        st.success("✅ Governance-ready documentation")

# TAB 7: RISK TAXONOMY
with tab7:
    st.markdown("### Risk Taxonomy")
    
    taxonomy = load_taxonomy_data()
    
    # Summary
    total_controls = sum(cat['controls'] for cat in taxonomy.values())
    avg_effectiveness = np.mean([cat['effectiveness'] for cat in taxonomy.values()])
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Risk Categories", len(taxonomy))
    with col2:
        st.metric("Total Controls", total_controls)
    with col3:
        st.metric("Avg Effectiveness", f"{avg_effectiveness:.1%}")
    with col4:
        st.metric("Compliance Frameworks", 3)
    
    st.markdown("---")
    
    # Display taxonomy
    for category, details in taxonomy.items():
        with st.expander(f"📋 **{category}** ({details['controls']} controls)", expanded=False):
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**Subcategories:**")
                for sub in details['subcategories']:
                    st.markdown(f"- {sub}")
            
            with col2:
                st.metric("Controls", details['controls'])
                st.metric("Effectiveness", f"{details['effectiveness']:.1%}")
            
            # Effectiveness gauge
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=details['effectiveness'] * 100,
                domain={'x': [0, 1], 'y': [0, 1]},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "#10b981"},
                    'steps': [
                        {'range': [0, 70], 'color': "#fee2e2"},
                        {'range': [70, 85], 'color': "#fef3c7"},
                        {'range': [85, 100], 'color': "#d1fae5"}
                    ]
                },
                title={'text': "Control Effectiveness"}
            ))
            fig.update_layout(height=250)
            st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # Compliance mapping
    st.markdown("#### Compliance Framework Mapping")
    
    compliance_data = pd.DataFrame({
        'Framework': ['GDPR', 'PCI DSS', 'AML/KYC'],
        'Requirements': [3, 2, 3],
        'Controls': [5, 5, 7],
        'Coverage': [0.95, 0.98, 0.92]
    })
    
    fig = px.bar(compliance_data, x='Framework', y='Coverage',
                color='Framework',
                color_discrete_sequence=['#3b82f6', '#8b5cf6', '#10b981'])
    fig.update_layout(height=300, yaxis_range=[0, 1.0], showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

# Footer
st.markdown("---")
col1, col2, col3 = st.columns(3)
with col1:
    st.markdown("**Platform Version:** 1.0.0")
with col2:
    st.markdown(f"**Last Updated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
with col3:
    st.markdown("**Status:** ✅ All Systems Operational")

# Auto-refresh
if st.checkbox("🔄 Auto-refresh (every 5 seconds)"):
    time.sleep(5)
    st.rerun()
