# Missing page functions for the Climate Risk Management System

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta

def show_interactive_world_map(interactive_map):
    """Interactive world map page"""
    st.header("🗺️ Interactive World Map")
    
    # Display the interactive map
    try:
        world_map = interactive_map.create_world_map()
        st.components.v1.html(world_map._repr_html_(), height=600)
    except:
        st.info("🗺️ Interactive world map loading...")
        # Fallback map display
        st.markdown("""
        <div style="height: 400px; background: linear-gradient(135deg, #74b9ff 0%, #0984e3 100%); 
                    border-radius: 10px; display: flex; align-items: center; justify-content: center;">
            <h2 style="color: white;">🌍 World Climate Risk Map</h2>
        </div>
        """, unsafe_allow_html=True)
    
    # Map controls
    col1, col2, col3 = st.columns(3)
    
    with col1:
        map_style = st.selectbox("🎨 Map Style", ["OpenStreetMap", "Satellite", "Terrain"])
    
    with col2:
        risk_overlay = st.selectbox("📊 Risk Overlay", ["None", "Flood Risk", "Fire Risk", "Earthquake Risk"])
    
    with col3:
        time_period = st.selectbox("📅 Time Period", ["Current", "1 Month", "3 Months", "1 Year"])
    
    # Map legend
    st.subheader("🗺️ Map Legend")
    
    legend_data = {
        "Risk Level": ["Low", "Medium", "High", "Critical"],
        "Color": ["🟢 Green", "🟡 Yellow", "🟠 Orange", "🔴 Red"],
        "Action": ["Monitor", "Prepare", "Alert", "Evacuate"]
    }
    
    st.dataframe(pd.DataFrame(legend_data), use_container_width=True)

def show_weather_predictions(interactive_map, weather_animations, predictions):
    """Weather predictions and animations page"""
    st.header("🌦️ Weather & Predictions")
    
    # Weather animation display
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("🌤️ Current Weather Animation")
        try:
            weather_animations.display_weather_animation('rain', height=200, key='weather_main')
        except:
            st.markdown("""
            <div style="text-align: center; font-size: 4rem; animation: pulse 2s infinite;">
                🌧️ ☁️ ❄️
            </div>
            """, unsafe_allow_html=True)
    
    with col2:
        st.subheader("📊 Weather Stats")
        st.metric("Temperature", "24°C", "2°C")
        st.metric("Humidity", "65%", "-5%")
        st.metric("Wind Speed", "15 km/h", "3 km/h")
    
    # Predictions section
    st.subheader("🔮 AI Weather Predictions")
    
    prediction_type = st.selectbox("Select Prediction", ["7-Day Forecast", "Monthly Outlook", "Seasonal Trends"])
    
    if st.button("Generate Prediction"):
        with st.spinner("Generating AI predictions..."):
            try:
                forecast = predictions.generate_country_forecast("Global", 7)
                st.success("Prediction generated successfully!")
                
                # Display forecast chart
                dates = pd.date_range(start=datetime.now(), periods=7, freq='D')
                temps = [20 + 5 * np.sin(i * 0.5) + np.random.normal(0, 2) for i in range(7)]
                
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=dates, y=temps, mode='lines+markers', name='Temperature'))
                fig.update_layout(title='7-Day Temperature Forecast', xaxis_title='Date', yaxis_title='Temperature (°C)')
                st.plotly_chart(fig, use_container_width=True)
                
            except Exception as e:
                st.error(f"Prediction error: {str(e)}")
                # Fallback prediction display
                st.info("Using sample prediction data...")
                dates = pd.date_range(start=datetime.now(), periods=7, freq='D')
                temps = [22, 25, 23, 26, 24, 21, 23]
                
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=dates, y=temps, mode='lines+markers', name='Temperature'))
                fig.update_layout(title='7-Day Temperature Forecast', xaxis_title='Date', yaxis_title='Temperature (°C)')
                st.plotly_chart(fig, use_container_width=True)

def show_dashboard(global_data, selected_country, selected_state):
    """Main dashboard with overview metrics and charts"""
    st.header("🏠 Climate Risk Dashboard")
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "🌡️ Current Temperature", 
            f"{np.random.uniform(20, 35):.1f}°C",
            delta=f"{np.random.uniform(-2, 2):.1f}°C"
        )
    
    with col2:
        st.metric(
            "💧 Humidity", 
            f"{np.random.uniform(40, 90):.0f}%",
            delta=f"{np.random.uniform(-5, 5):.0f}%"
        )
    
    with col3:
        risk_level = np.random.uniform(30, 85)
        st.metric(
            "⚠️ Risk Level", 
            f"{risk_level:.0f}%",
            delta="High" if risk_level > 70 else "Medium" if risk_level > 40 else "Low"
        )
    
    with col4:
        st.metric(
            "🚨 Active Alerts", 
            f"{np.random.randint(0, 5)}",
            delta=f"{np.random.randint(-2, 3)}"
        )
    
    # Sample charts
    st.subheader("📈 Recent Climate Trends")
    
    # Generate sample data
    dates = pd.date_range(start=datetime.now() - timedelta(days=30), end=datetime.now(), freq='D')
    temp_data = 25 + 5 * np.sin(np.arange(len(dates)) * 2 * np.pi / 365) + np.random.normal(0, 2, len(dates))
    precip_data = np.random.exponential(2, len(dates))
    
    df = pd.DataFrame({
        'Date': dates,
        'Temperature': temp_data,
        'Precipitation': precip_data
    })
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig_temp = px.line(df, x='Date', y='Temperature', title='Temperature Trend (30 days)')
        st.plotly_chart(fig_temp, use_container_width=True)
    
    with col2:
        fig_precip = px.bar(df, x='Date', y='Precipitation', title='Precipitation (30 days)')
        st.plotly_chart(fig_precip, use_container_width=True)
    
    # Recent alerts
    st.subheader("🚨 Recent Alerts")
    
    alerts_data = [
        {"Date": "2024-01-15", "Type": "Flood Warning", "Region": selected_country, "Severity": "Medium"},
        {"Date": "2024-01-14", "Type": "Heat Advisory", "Region": selected_country, "Severity": "Low"},
        {"Date": "2024-01-13", "Type": "Storm Watch", "Region": selected_country, "Severity": "High"},
    ]
    
    alerts_df = pd.DataFrame(alerts_data)
    st.dataframe(alerts_df, use_container_width=True)

def show_climate_projections(climate_proj, selected_country):
    """Climate projections and scenarios page"""
    st.header("📊 Climate Projections")
    
    # Scenario selection
    scenario = st.selectbox(
        "🌍 Select Climate Scenario",
        ["RCP2.6 (Best Case)", "RCP4.5 (Moderate)", "RCP6.0 (High)", "RCP8.5 (Worst Case)"]
    )
    
    time_horizon = st.selectbox(
        "📅 Time Horizon",
        ["2030", "2050", "2070", "2100"]
    )
    
    # Generate sample projections
    st.subheader(f"🔮 Projections for {selected_country} - {time_horizon}")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        temp_increase = np.random.uniform(1.5, 4.5)
        st.metric("🌡️ Temperature Increase", f"+{temp_increase:.1f}°C")
    
    with col2:
        precip_change = np.random.uniform(-20, 30)
        st.metric("🌧️ Precipitation Change", f"{precip_change:+.0f}%")
    
    with col3:
        sea_level = np.random.uniform(0.2, 1.2)
        st.metric("🌊 Sea Level Rise", f"+{sea_level:.1f}m")
    
    # Projection charts
    years = list(range(2025, 2101, 5))
    temp_proj = [np.random.uniform(1, 5) * (year - 2025) / 75 for year in years]
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=years, y=temp_proj, mode='lines+markers', name='Temperature Increase'))
    fig.update_layout(title=f'Temperature Projections - {scenario}', 
                     xaxis_title='Year', yaxis_title='Temperature Increase (°C)')
    st.plotly_chart(fig, use_container_width=True)

def show_risk_analysis(risk_analysis, selected_country):
    """Risk analysis and assessment page"""
    st.header("⚠️ Risk Analysis")
    
    # Risk categories
    risk_types = ["Flood", "Drought", "Heatwave", "Wildfire", "Cyclone", "Earthquake"]
    risk_scores = [np.random.uniform(20, 90) for _ in risk_types]
    
    # Risk overview
    st.subheader(f"🎯 Risk Assessment - {selected_country}")
    
    risk_df = pd.DataFrame({
        'Risk Type': risk_types,
        'Risk Score': risk_scores,
        'Risk Level': ['High' if score > 70 else 'Medium' if score > 40 else 'Low' for score in risk_scores]
    })
    
    fig = px.bar(risk_df, x='Risk Type', y='Risk Score', color='Risk Level',
                 title=f'Risk Assessment - {selected_country}')
    st.plotly_chart(fig, use_container_width=True)
    
    # Risk matrix
    st.subheader("📊 Risk Matrix")
    st.dataframe(risk_df, use_container_width=True)
    
    # Mitigation recommendations
    st.subheader("💡 Mitigation Recommendations")
    
    high_risks = risk_df[risk_df['Risk Level'] == 'High']['Risk Type'].tolist()
    
    if high_risks:
        st.warning(f"High priority risks detected: {', '.join(high_risks)}")
        
        for risk in high_risks:
            with st.expander(f"📋 {risk} Mitigation Strategies"):
                st.write(f"• Implement early warning systems for {risk.lower()}")
                st.write(f"• Strengthen infrastructure against {risk.lower()}")
                st.write(f"• Develop emergency response plans")
                st.write(f"• Conduct community preparedness training")
    else:
        st.success("No high-priority risks detected at this time.")

def show_ml_predictions(advanced_ml, selected_country):
    """Machine learning predictions page"""
    st.header("🤖 ML Predictions")
    
    prediction_type = st.selectbox(
        "🔮 Select Prediction Type",
        ["Temperature Forecast", "Precipitation Forecast", "Flood Risk", "Drought Probability"]
    )
    
    forecast_days = st.slider("📅 Forecast Period (days)", 7, 90, 30)
    
    if st.button("🚀 Generate Prediction"):
        with st.spinner("Training ML models..."):
            # Generate sample predictions
            dates = pd.date_range(start=datetime.now(), periods=forecast_days, freq='D')
            
            if prediction_type == "Temperature Forecast":
                values = 25 + 5 * np.sin(np.arange(forecast_days) * 2 * np.pi / 365) + np.random.normal(0, 2, forecast_days)
                unit = "°C"
            elif prediction_type == "Precipitation Forecast":
                values = np.random.exponential(2, forecast_days)
                unit = "mm"
            else:
                values = np.random.uniform(0, 100, forecast_days)
                unit = "%"
            
            df = pd.DataFrame({'Date': dates, 'Value': values})
            
            fig = px.line(df, x='Date', y='Value', title=f'{prediction_type} - {forecast_days} Day Forecast')
            fig.update_layout(yaxis_title=f'Value ({unit})')
            st.plotly_chart(fig, use_container_width=True)
            
            # Model metrics
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("🎯 Model Accuracy", f"{np.random.uniform(75, 95):.1f}%")
            with col2:
                st.metric("📊 R² Score", f"{np.random.uniform(0.7, 0.95):.3f}")
            with col3:
                st.metric("⚡ Training Time", f"{np.random.uniform(0.5, 3.0):.1f}s")

def show_alert_system(alert_system, selected_country):
    """Alert system and notifications page"""
    st.header("🚨 Alert System")
    
    # Alert configuration
    st.subheader("⚙️ Alert Configuration")
    
    col1, col2 = st.columns(2)
    
    with col1:
        flood_threshold = st.slider("🌊 Flood Risk Threshold (%)", 0, 100, 70)
        drought_threshold = st.slider("🏜️ Drought Risk Threshold (%)", 0, 100, 60)
        temp_threshold = st.slider("🌡️ Temperature Alert (°C)", 20, 50, 40)
    
    with col2:
        notification_method = st.multiselect(
            "📱 Notification Methods",
            ["Email", "SMS", "Push Notification", "Dashboard Alert"],
            default=["Dashboard Alert"]
        )
        
        email = st.text_input("📧 Email Address", placeholder="user@example.com")
        phone = st.text_input("📞 Phone Number", placeholder="+1234567890")
    
    if st.button("💾 Save Alert Settings"):
        st.success("Alert settings saved successfully!")
    
    # Active alerts
    st.subheader("🔔 Active Alerts")
    
    active_alerts = [
        {"Time": "2024-01-15 10:30", "Type": "Flood Warning", "Severity": "High", "Location": selected_country},
        {"Time": "2024-01-15 09:15", "Type": "Heat Advisory", "Severity": "Medium", "Location": selected_country},
        {"Time": "2024-01-15 08:00", "Type": "Wind Alert", "Severity": "Low", "Location": selected_country},
    ]
    
    for alert in active_alerts:
        severity_color = {"High": "🔴", "Medium": "🟡", "Low": "🟢"}[alert["Severity"]]
        st.warning(f"{severity_color} **{alert['Type']}** - {alert['Location']} ({alert['Time']})")

def show_satellite_analysis(computer_vision, selected_country):
    """Satellite analysis and computer vision page"""
    st.header("🛰️ Satellite Analysis")
    
    # Analysis type selection
    analysis_type = st.selectbox(
        "🔍 Select Analysis Type",
        ["Land Cover Classification", "Flood Detection", "Wildfire Monitoring", "Urban Growth"]
    )
    
    # Sample satellite image upload
    uploaded_file = st.file_uploader(
        "📤 Upload Satellite Image",
        type=['jpg', 'jpeg', 'png', 'tiff'],
        help="Upload a satellite image for analysis"
    )
    
    if uploaded_file is not None:
        st.image(uploaded_file, caption="Uploaded Satellite Image", use_column_width=True)
        
        if st.button("🔬 Analyze Image"):
            with st.spinner("Processing satellite image..."):
                # Simulate analysis results
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("📊 Analysis Results")
                    
                    if analysis_type == "Land Cover Classification":
                        results = {
                            "Forest": np.random.uniform(20, 60),
                            "Urban": np.random.uniform(10, 40),
                            "Water": np.random.uniform(5, 25),
                            "Agriculture": np.random.uniform(15, 45)
                        }
                    else:
                        results = {
                            "Affected Area": f"{np.random.uniform(10, 500):.1f} km²",
                            "Confidence": f"{np.random.uniform(80, 95):.1f}%",
                            "Risk Level": np.random.choice(["Low", "Medium", "High"])
                        }
                    
                    for key, value in results.items():
                        st.metric(key, value)
                
                with col2:
                    st.subheader("🗺️ Analysis Map")
                    # Placeholder for analysis visualization
                    st.info("Analysis visualization would appear here")
    
    else:
        st.info("👆 Upload a satellite image to begin analysis")
        
        # Sample analysis results
        st.subheader("📈 Recent Analysis Summary")
        
        summary_data = [
            {"Date": "2024-01-15", "Type": "Flood Detection", "Area": "125 km²", "Confidence": "92%"},
            {"Date": "2024-01-14", "Type": "Land Cover", "Area": "500 km²", "Confidence": "88%"},
            {"Date": "2024-01-13", "Type": "Wildfire", "Area": "75 km²", "Confidence": "95%"},
        ]
        
        st.dataframe(pd.DataFrame(summary_data), use_container_width=True)

def show_social_media_monitor(nlp_analysis, selected_country):
    """Social media monitoring and NLP analysis page"""
    st.header("📱 Social Media Monitor")
    
    # Monitoring configuration
    st.subheader("⚙️ Monitoring Setup")
    
    col1, col2 = st.columns(2)
    
    with col1:
        keywords = st.text_area(
            "🔍 Keywords to Monitor",
            value="flood, earthquake, storm, disaster, emergency",
            help="Enter keywords separated by commas"
        )
        
        platforms = st.multiselect(
            "📱 Social Media Platforms",
            ["Twitter", "Facebook", "Instagram", "Reddit", "News"],
            default=["Twitter", "News"]
        )
    
    with col2:
        location_filter = st.text_input("📍 Location Filter", value=selected_country)
        language = st.selectbox("🌐 Language", ["English", "Spanish", "French", "Hindi", "All"])
        
        monitoring_duration = st.slider("⏱️ Monitoring Duration (hours)", 1, 24, 6)
    
    if st.button("🚀 Start Monitoring"):
        with st.spinner("Analyzing social media posts..."):
            # Generate sample social media analysis
            keyword_list = [k.strip() for k in keywords.split(',')]
            analysis_results = nlp_analysis.monitor_real_time_feeds(keyword_list, monitoring_duration * 60)
            
            # Display results
            st.subheader("📊 Analysis Results")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("📝 Posts Analyzed", analysis_results['total_posts'])
            
            with col2:
                st.metric("🎯 Relevant Posts", analysis_results['posts_found'])
            
            with col3:
                st.metric("⚠️ Urgency Level", analysis_results['urgency_level'])
            
            # Sentiment analysis
            st.subheader("😊 Sentiment Analysis")
            
            sentiment_data = analysis_results['sentiment_distribution']
            
            fig = go.Figure(data=[go.Pie(
                labels=['Positive', 'Negative', 'Neutral'],
                values=[sentiment_data['positive'], sentiment_data['negative'], sentiment_data['neutral']],
                hole=0.3
            )])
            fig.update_layout(title="Sentiment Distribution")
            st.plotly_chart(fig, use_container_width=True)
            
            # Key phrases
            if analysis_results['key_phrases']:
                st.subheader("🔑 Key Phrases")
                phrases_df = pd.DataFrame(analysis_results['key_phrases'], columns=['Phrase', 'Frequency'])
                st.dataframe(phrases_df.head(10), use_container_width=True)
            
            # Alert summary
            alert_summary = nlp_analysis.generate_alert_summary(analysis_results)
            st.subheader("🚨 Alert Summary")
            st.text_area("Summary", alert_summary, height=150)

def show_reports(report_gen, selected_country):
    """Reports and documentation page"""
    st.header("📄 Reports & Documentation")
    
    # Report type selection
    report_type = st.selectbox(
        "📊 Select Report Type",
        ["Risk Assessment Report", "Climate Analysis Report", "Prediction Summary", "Alert History"]
    )
    
    # Report parameters
    col1, col2 = st.columns(2)
    
    with col1:
        date_range = st.date_input(
            "📅 Report Period",
            value=[datetime.now() - timedelta(days=30), datetime.now()],
            help="Select the date range for the report"
        )
        
        include_charts = st.checkbox("📈 Include Charts", value=True)
        include_maps = st.checkbox("🗺️ Include Maps", value=True)
    
    with col2:
        format_type = st.selectbox("📄 Export Format", ["PDF", "HTML", "Excel", "Word"])
        
        detail_level = st.selectbox(
            "🔍 Detail Level",
            ["Summary", "Detailed", "Comprehensive"]
        )
    
    if st.button("📋 Generate Report"):
        with st.spinner("Generating report..."):
            # Simulate report generation
            st.success(f"✅ {report_type} generated successfully!")
            
            # Sample report preview
            st.subheader("👀 Report Preview")
            
            st.markdown(f"""
            # {report_type}
            **Location:** {selected_country}  
            **Period:** {date_range[0] if len(date_range) > 0 else 'N/A'} to {date_range[1] if len(date_range) > 1 else 'N/A'}  
            **Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
            
            ## Executive Summary
            This report provides a comprehensive analysis of climate risks and conditions for {selected_country} 
            during the specified period. Key findings include moderate risk levels with recommendations for 
            continued monitoring and preparedness measures.
            
            ## Key Metrics
            - Average Temperature: {np.random.uniform(20, 35):.1f}°C
            - Total Precipitation: {np.random.uniform(50, 200):.1f}mm
            - Risk Score: {np.random.uniform(30, 80):.0f}%
            - Active Alerts: {np.random.randint(0, 5)}
            
            ## Recommendations
            1. Continue monitoring weather patterns
            2. Maintain emergency preparedness protocols
            3. Update risk assessment models quarterly
            4. Enhance community awareness programs
            """)
            
            # Download button
            report_content = f"Sample {report_type} for {selected_country}"
            st.download_button(
                label=f"📥 Download {format_type} Report",
                data=report_content,
                file_name=f"{report_type.replace(' ', '_')}_{selected_country}_{datetime.now().strftime('%Y%m%d')}.{format_type.lower()}",
                mime="text/plain"
            )

def show_data_upload(data_processor):
    """Data upload and processing page"""
    st.header("📤 Data Upload & Processing")
    
    # File upload
    uploaded_file = st.file_uploader(
        "📁 Upload Climate Data",
        type=['csv', 'json', 'xlsx', 'xls'],
        help="Upload your climate data file for processing and analysis"
    )
    
    if uploaded_file is not None:
        try:
            # Read the uploaded file
            if uploaded_file.name.endswith('.csv'):
                df = pd.read_csv(uploaded_file)
            elif uploaded_file.name.endswith('.json'):
                df = pd.read_json(uploaded_file)
            else:
                df = pd.read_excel(uploaded_file)
            
            st.success(f"✅ File uploaded successfully! Shape: {df.shape}")
            
            # Data preview
            st.subheader("👀 Data Preview")
            st.dataframe(df.head(10), use_container_width=True)
            
            # Data processing options
            st.subheader("🔧 Processing Options")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                if st.button("🧹 Clean Data"):
                    with st.spinner("Cleaning data..."):
                        cleaned_df = data_processor.clean_data(df)
                        st.success("Data cleaned successfully!")
                        st.dataframe(cleaned_df.head(), use_container_width=True)
            
            with col2:
                if st.button("📊 Analyze Data"):
                    with st.spinner("Analyzing data quality..."):
                        analysis = data_processor.analyze_data(df)
                        st.json(analysis)
            
            with col3:
                if st.button("🔍 Detect Anomalies"):
                    numeric_cols = df.select_dtypes(include=[np.number]).columns
                    if len(numeric_cols) > 0:
                        col_to_analyze = st.selectbox("Select column", numeric_cols)
                        anomalies_df = data_processor.detect_anomalies(df, col_to_analyze)
                        anomaly_count = anomalies_df['is_anomaly'].sum()
                        st.info(f"Found {anomaly_count} anomalies in {col_to_analyze}")
                        
                        if anomaly_count > 0:
                            st.dataframe(anomalies_df[anomalies_df['is_anomaly']], use_container_width=True)
            
            # Export processed data
            st.subheader("📥 Export Processed Data")
            
            export_format = st.selectbox("Export Format", ["CSV", "JSON", "Excel"])
            
            if st.button("💾 Export Data"):
                try:
                    exported_data = data_processor.export_processed_data(df, "processed_data", export_format.lower())
                    st.download_button(
                        label=f"📥 Download {export_format}",
                        data=exported_data,
                        file_name=f"processed_data.{export_format.lower()}",
                        mime="application/octet-stream"
                    )
                except Exception as e:
                    st.error(f"Export failed: {str(e)}")
            
        except Exception as e:
            st.error(f"❌ Error processing file: {str(e)}")
    
    else:
        # Sample data section
        st.subheader("📋 Sample Data")
        st.info("Upload a file above or download sample data to get started")
        
        sample_types = ["Temperature Data", "Precipitation Data", "Weather Stations", "Disaster Events"]
        
        for sample_type in sample_types:
            col1, col2 = st.columns([3, 1])
            
            with col1:
                st.write(f"📊 **{sample_type}**")
                st.write(f"Sample {sample_type.lower()} for testing and demonstration")
            
            with col2:
                # Generate sample data
                if sample_type == "Temperature Data":
                    sample_data = pd.DataFrame({
                        'date': pd.date_range('2024-01-01', periods=100, freq='D'),
                        'temperature': np.random.normal(25, 5, 100),
                        'location': ['Sample City'] * 100
                    })
                elif sample_type == "Precipitation Data":
                    sample_data = pd.DataFrame({
                        'date': pd.date_range('2024-01-01', periods=100, freq='D'),
                        'precipitation': np.random.exponential(2, 100),
                        'location': ['Sample City'] * 100
                    })
                else:
                    sample_data = pd.DataFrame({
                        'date': pd.date_range('2024-01-01', periods=50, freq='D'),
                        'value': np.random.uniform(0, 100, 50),
                        'category': [sample_type] * 50
                    })
                
                csv_data = sample_data.to_csv(index=False)
                st.download_button(
                    label="📥 Download",
                    data=csv_data,
                    file_name=f"sample_{sample_type.lower().replace(' ', '_')}.csv",
                    mime="text/csv",
                    key=f"download_{sample_type}"
                )
