"""
Real-time monitoring dashboard for transaction risk system.
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import json
import pickle
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.models.predictor import RiskPredictor
from src.utils.config import load_config


class FraudMonitoringDashboard:
    """Real-time fraud monitoring dashboard."""
    
    def __init__(self):
        self.config = load_config()
        self.model = None
        self.predictor = None
        self.load_model()
        
    def load_model(self):
        """Load the trained model."""
        try:
            model_path = self.config.get('model_path', 'models/best_model.pkl')
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
            
            self.predictor = RiskPredictor(model_data['model'])
            self.predictor.scalers = model_data.get('scalers', {})
            self.predictor.encoders = model_data.get('encoders', {})
            st.success("Model loaded successfully!")
        except Exception as e:
            st.error(f"Failed to load model: {str(e)}")
    
    def run(self):
        """Run the Streamlit dashboard."""
        st.set_page_config(
            page_title="Transaction Risk Monitoring Dashboard",
            page_icon="💰",
            layout="wide"
        )
        
        # Custom CSS
        st.markdown("""
        <style>
        .main-header {
            font-size: 2.5rem;
            color: #1f77b4;
            text-align: center;
            margin-bottom: 2rem;
        }
        .metric-card {
            background-color: #f0f2f6;
            padding: 1rem;
            border-radius: 0.5rem;
            text-align: center;
        }
        .high-risk {
            color: #d62728;
            font-weight: bold;
        }
        .medium-risk {
            color: #ff7f0e;
            font-weight: bold;
        }
        .low-risk {
            color: #2ca02c;
            font-weight: bold;
        }
        </style>
        """, unsafe_allow_html=True)
        
        # Header
        st.markdown('<h1 class="main-header">💰 Transaction Risk & Fraud Detection Dashboard</h1>', 
                   unsafe_allow_html=True)
        
        # Sidebar
        with st.sidebar:
            st.header("Dashboard Controls")
            
            view_mode = st.selectbox(
                "View Mode",
                ["Real-time Monitoring", "Historical Analysis", "Model Performance"]
            )
            
            time_range = st.selectbox(
                "Time Range",
                ["Last 24 hours", "Last 7 days", "Last 30 days", "Custom"]
            )
            
            if time_range == "Custom":
                start_date = st.date_input("Start Date")
                end_date = st.date_input("End Date")
            
            refresh_rate = st.slider(
                "Refresh Rate (seconds)",
                min_value=5,
                max_value=60,
                value=30
            )
            
            st.divider()
            
            # Alert settings
            st.subheader("Alert Settings")
            risk_threshold = st.slider(
                "Risk Threshold for Alerts",
                min_value=0.0,
                max_value=1.0,
                value=0.7,
                step=0.05
            )
            
            if st.button("🔄 Refresh Data", use_container_width=True):
                st.rerun()
        
        # Main content based on view mode
        if view_mode == "Real-time Monitoring":
            self.show_real_time_monitoring(risk_threshold)
        elif view_mode == "Historical Analysis":
            self.show_historical_analysis()
        elif view_mode == "Model Performance":
            self.show_model_performance()
    
    def show_real_time_monitoring(self, risk_threshold: float):
        """Show real-time monitoring view."""
        col1, col2, col3, col4 = st.columns(4)
        
        # Key metrics
        with col1:
            st.metric("Total Transactions", "1,234", "↑ 12%")
        with col2:
            st.metric("Fraud Detected", "23", "↓ 3%")
        with col3:
            st.metric("Avg Risk Score", "0.15", "↓ 0.02")
        with col4:
            st.metric("Response Time", "45ms", "↑ 5ms")
        
        st.divider()
        
        # Risk distribution
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Risk Score Distribution")
            
            # Sample risk scores
            risk_scores = np.random.beta(2, 8, 1000)
            fig = px.histogram(
                x=risk_scores,
                nbins=50,
                title="Risk Score Distribution",
                labels={'x': 'Risk Score', 'y': 'Count'}
            )
            
            # Add threshold line
            fig.add_vline(
                x=risk_threshold,
                line_dash="dash",
                line_color="red",
                annotation_text=f"Alert Threshold: {risk_threshold}"
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("High-Risk Transactions")
            
            # Sample high-risk transactions
            high_risk_data = pd.DataFrame({
                'Time': [datetime.now() - timedelta(minutes=i*10) for i in range(10)],
                'Amount': np.random.uniform(100, 5000, 10),
                'Risk Score': np.random.uniform(0.7, 0.99, 10),
                'Customer': [f'CUST_{i:04d}' for i in range(10)],
                'Merchant': [f'MERCH_{i:03d}' for i in range(10)]
            })
            
            st.dataframe(
                high_risk_data.style.apply(
                    lambda x: ['background-color: #ffcccc' if v > 0.9 
                              else ('background-color: #ffe6cc' if v > 0.7 
                                    else '') for v in x],
                    subset=['Risk Score']
                ),
                use_container_width=True
            )
        
        # Alerts panel
        st.subheader("🚨 Recent Alerts")
        
        alerts = pd.DataFrame({
            'Timestamp': [datetime.now() - timedelta(minutes=i*15) for i in range(5)],
            'Transaction ID': [f'TX_{np.random.randint(10000, 99999)}' for _ in range(5)],
            'Risk Score': np.random.uniform(0.8, 0.99, 5),
            'Amount': [f'${x:,.2f}' for x in np.random.uniform(500, 10000, 5)],
            'Status': ['New', 'Investigating', 'Resolved', 'New', 'Investigating'],
            'Priority': ['High', 'High', 'Medium', 'High', 'Medium']
        })
        
        for _, alert in alerts.iterrows():
            risk_class = "high-risk" if alert['Risk Score'] > 0.9 else "medium-risk"
            
            with st.expander(
                f"{alert['Timestamp'].strftime('%H:%M:%S')} - {alert['Transaction ID']} "
                f"- Risk: <span class='{risk_class}'>{alert['Risk Score']:.3f}</span>",
                expanded=False
            ):
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.write(f"**Amount:** {alert['Amount']}")
                with col2:
                    st.write(f"**Status:** {alert['Status']}")
                with col3:
                    st.write(f"**Priority:** {alert['Priority']}")
                
                if st.button("Investigate", key=f"investigate_{alert['Transaction ID']}"):
                    st.info(f"Detailed investigation started for {alert['Transaction ID']}")
        
        # Real-time chart
        st.subheader("📈 Real-time Risk Trends")
        
        # Generate sample time series data
        time_points = pd.date_range(
            start=datetime.now() - timedelta(hours=6),
            end=datetime.now(),
            freq='5min'
        )
        
        risk_trend = pd.DataFrame({
            'Time': time_points,
            'Risk Score': np.sin(np.linspace(0, 10, len(time_points))) * 0.2 + 0.3 + np.random.normal(0, 0.05, len(time_points)),
            'Fraud Rate': np.abs(np.cos(np.linspace(0, 8, len(time_points)))) * 0.1 + 0.02 + np.random.normal(0, 0.02, len(time_points))
        })
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=risk_trend['Time'],
            y=risk_trend['Risk Score'],
            name='Average Risk Score',
            line=dict(color='blue', width=2)
        ))
        
        fig.add_trace(go.Scatter(
            x=risk_trend['Time'],
            y=risk_trend['Fraud Rate'],
            name='Fraud Rate',
            line=dict(color='red', width=2),
            yaxis='y2'
        ))
        
        fig.update_layout(
            title='Risk Score and Fraud Rate Over Time',
            xaxis_title='Time',
            yaxis_title='Risk Score',
            yaxis2=dict(
                title='Fraud Rate',
                overlaying='y',
                side='right'
            ),
            hovermode='x unified'
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    def show_historical_analysis(self):
        """Show historical analysis view."""
        st.header("📊 Historical Analysis")
        
        col1, col2 = st.columns([1, 3])
        
        with col1:
            analysis_type = st.selectbox(
                "Analysis Type",
                ["Fraud Patterns", "Customer Behavior", "Merchant Risk", "Time Analysis"]
            )
            
            group_by = st.selectbox(
                "Group By",
                ["Hour of Day", "Day of Week", "Merchant Category", "Transaction Type"]
            )
        
        with col2:
            # Generate sample historical data
            dates = pd.date_range(start='2023-01-01', end='2023-12-31', freq='D')
            
            if group_by == "Hour of Day":
                categories = [f"{i:02d}:00" for i in range(24)]
                values = np.random.exponential(1, 24)
            elif group_by == "Day of Week":
                categories = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
                values = np.random.uniform(0.5, 2, 7)
            elif group_by == "Merchant Category":
                categories = ['Electronics', 'Clothing', 'Groceries', 'Travel', 'Luxury']
                values = np.random.uniform(0.1, 3, 5)
            else:
                categories = ['Online', 'In-Store', 'ATM', 'Mobile']
                values = np.random.uniform(0.2, 1.5, 4)
            
            fig = px.bar(
                x=categories,
                y=values,
                title=f"Fraud Rate by {group_by}",
                labels={'x': group_by, 'y': 'Fraud Rate'},
                color=values,
                color_continuous_scale='RdYlGn_r'
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        # Time series analysis
        st.subheader("📈 Time Series Analysis")
        
        # Generate sample time series
        time_index = pd.date_range(start='2023-01-01', end='2023-12-31', freq='W')
        fraud_rate = np.sin(np.linspace(0, 8, len(time_index))) * 0.05 + 0.1 + np.random.normal(0, 0.02, len(time_index))
        
        fig = px.line(
            x=time_index,
            y=fraud_rate,
            title='Fraud Rate Over Time',
            labels={'x': 'Date', 'y': 'Fraud Rate'}
        )
        
        # Add rolling average
        window = 4
        rolling_avg = pd.Series(fraud_rate).rolling(window=window).mean()
        fig.add_scatter(
            x=time_index,
            y=rolling_avg,
            mode='lines',
            name=f'{window}-Week Rolling Average',
            line=dict(color='red', width=3)
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    def show_model_performance(self):
        """Show model performance view."""
        st.header("🤖 Model Performance")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Model Metrics")
            
            metrics = {
                'AUC-ROC': 0.953,
                'Precision': 0.921,
                'Recall': 0.879,
                'F1-Score': 0.899,
                'Accuracy': 0.991
            }
            
            for metric, value in metrics.items():
                st.metric(metric, f"{value:.3f}")
        
        with col2:
            st.subheader("Confusion Matrix")
            
            # Sample confusion matrix
            cm = np.array([[9850, 50], [120, 880]])
            
            fig = px.imshow(
                cm,
                text_auto=True,
                labels=dict(x="Predicted", y="Actual", color="Count"),
                x=['Legitimate', 'Fraud'],
                y=['Legitimate', 'Fraud'],
                title="Confusion Matrix",
                color_continuous_scale='Blues'
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        # Feature importance
        st.subheader("🔍 Feature Importance")
        
        # Sample feature importance
        features = [
            'transaction_amount', 'time_since_last_tx', 
            'customer_avg_amount', 'is_unusual_location',
            'transaction_hour', 'merchant_fraud_rate',
            'device_type_mobile', 'is_weekend',
            'currency_USD', 'customer_tx_count_24h'
        ]
        
        importance = np.random.exponential(1, len(features))
        importance = importance / importance.sum()
        
        importance_df = pd.DataFrame({
            'Feature': features,
            'Importance': importance
        }).sort_values('Importance', ascending=True)
        
        fig = px.bar(
            importance_df,
            x='Importance',
            y='Feature',
            orientation='h',
            title='Top 10 Most Important Features',
            color='Importance',
            color_continuous_scale='Viridis'
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Model monitoring
        st.subheader("📊 Model Monitoring")
        
        # Drift detection
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Feature Drift Score", "0.12", "0.03")
        with col2:
            st.metric("Prediction Drift", "0.08", "-0.02")
        with col3:
            st.metric("Data Quality", "98.5%", "-1.2%")
        
        # Performance over time
        dates = pd.date_range(start='2023-01-01', end='2023-12-01', freq='M')
        auc_scores = 0.95 + np.random.normal(0, 0.02, len(dates))
        
        fig = px.line(
            x=dates,
            y=auc_scores,
            title='Model AUC-ROC Over Time',
            labels={'x': 'Date', 'y': 'AUC-ROC Score'}
        )
        
        fig.add_hline(y=0.9, line_dash="dash", line_color="red", 
                     annotation_text="Minimum Acceptable")
        
        st.plotly_chart(fig, use_container_width=True)


def main():
    """Main function to run the dashboard."""
    dashboard = FraudMonitoringDashboard()
    dashboard.run()


if __name__ == "__main__":
    main()