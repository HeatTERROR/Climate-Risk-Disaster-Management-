# 🌍 Climate Risk & Disaster Management System

A comprehensive AI/ML-powered platform for climate risk assessment, disaster prediction, and emergency management using Streamlit.

## 🚀 Features

### Core Capabilities
- **📊 Interactive Dashboard**: Real-time risk monitoring with dynamic visualizations
- **🤖 Machine Learning Models**: LSTM, Random Forest, and XGBoost for predictive analytics
- **🗺️ Geospatial Analysis**: Risk mapping and hotspot identification
- **🛰️ Computer Vision**: Satellite image analysis for disaster detection
- **📱 NLP Analysis**: Social media and news monitoring for real-time alerts
- **🚨 Alert System**: Automated risk assessment and notification system
- **📈 Visualization Suite**: Interactive charts, maps, and heatmaps
- **📋 Report Generation**: Automated PDF and CSV report creation

### Disaster Types Supported
- 🌊 **Floods**: Water level monitoring and flood risk prediction
- 🏜️ **Droughts**: Vegetation health and precipitation analysis
- 🔥 **Wildfires**: Fire risk assessment and burn scar detection
- 🌀 **Hurricanes/Cyclones**: Storm tracking and impact prediction
- 🏔️ **Landslides**: Terrain stability analysis
- 📊 **Multi-hazard Assessment**: Composite risk scoring

## 🛠️ Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup Instructions

1. **Clone or Download the Project**
   ```bash
   cd "Climate change and Disaster Management"
   ```

2. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Application**
   ```bash
   streamlit run app.py
   ```

4. **Access the Dashboard**
   - Open your web browser
   - Navigate to `http://localhost:8501`

## 📁 Project Structure

```
Climate change and Disaster Management/
├── app.py                          # Main Streamlit application
├── requirements.txt                # Python dependencies
├── README.md                      # Project documentation
└── modules/                       # Core modules
    ├── __init__.py
    ├── data_processor.py          # Data loading and preprocessing
    ├── ml_models.py               # Machine learning models
    ├── risk_analyzer.py           # Risk assessment algorithms
    ├── visualizations.py          # Charts and maps
    ├── alert_system.py            # Alert generation and management
    ├── computer_vision.py         # Satellite image analysis
    ├── nlp_analyzer.py            # Social media/news analysis
    └── report_generator.py        # PDF/CSV report generation
```

## 🎯 Usage Guide

### 1. Dashboard Overview
- View real-time risk metrics and active alerts
- Monitor global risk map with interactive markers
- Track recent alerts and system status

### 2. Data Upload & Management
- **Upload Files**: Support for CSV, JSON, XLSX formats
- **API Connections**: Weather APIs, satellite data sources
- **Sample Data**: Built-in datasets for testing

### 3. Risk Analysis
- **Individual Risk Types**: Analyze specific disaster risks
- **Composite Scoring**: Multi-hazard risk assessment
- **Hotspot Identification**: Cluster analysis for high-risk areas
- **Vulnerability Mapping**: Socio-economic risk factors

### 4. Predictions & Forecasting
- **Time Series Forecasting**: LSTM models for weather prediction
- **Risk Probability**: ML-based risk level classification
- **Trend Analysis**: Historical pattern recognition

### 5. Alerts & Recommendations
- **Automated Alerts**: Threshold-based alert generation
- **Risk Notifications**: Multi-level alert system
- **Action Recommendations**: Context-specific guidance
- **Alert Management**: Acknowledgment and resolution tracking

## 🔧 Configuration

### Alert Thresholds
Customize alert thresholds in `modules/alert_system.py`:
```python
alert_thresholds = {
    'flood': {'critical': 90, 'high': 70, 'medium': 50},
    'drought': {'critical': 85, 'high': 65, 'medium': 45},
    # ... customize as needed
}
```

### Risk Weights
Modify risk calculation weights in `modules/risk_analyzer.py`:
```python
vulnerability_factors = {
    'population_density': 0.25,
    'infrastructure_age': 0.20,
    # ... adjust weights
}
```

## 📊 Data Requirements

### Input Data Formats
The system supports various data types:

#### Weather Data
- **Required columns**: `date`, `temperature`, `humidity`, `precipitation`
- **Optional**: `wind_speed`, `pressure`, `cloud_cover`

#### Satellite Data
- **Required columns**: `date`, `latitude`, `longitude`, `ndvi`, `lst`
- **Optional**: `cloud_cover`, `surface_reflectance`

#### River/Water Data
- **Required columns**: `date`, `station_id`, `water_level`, `flow_rate`
- **Optional**: `turbidity`, `temperature`

#### Soil Data
- **Required columns**: `date`, `latitude`, `longitude`, `moisture_content`
- **Optional**: `temperature`, `ph_level`

### Sample Data Generation
The system includes built-in sample data generators for testing:
```python
from modules.data_processor import DataProcessor
processor = DataProcessor()
sample_data = processor.generate_sample_data('weather', days=365)
```

## 🤖 Machine Learning Models

### Available Models
1. **LSTM Networks**: Time series forecasting
2. **Random Forest**: Risk classification
3. **XGBoost**: Regression-based risk scoring
4. **Computer Vision**: CNN-based image analysis

### Model Training
```python
from modules.ml_models import MLModels
ml = MLModels()

# Train LSTM for rainfall prediction
result = ml.train_lstm_forecast(data, 'precipitation', epochs=50)

# Train Random Forest classifier
result = ml.train_random_forest_classifier(data, 'risk_level', feature_cols)
```

## 🗺️ Visualization Components

### Interactive Maps
- **Risk Heatmaps**: Folium-based risk visualization
- **Marker Clustering**: Location-based risk indicators
- **Layer Controls**: Toggle different data layers

### Charts & Graphs
- **Time Series**: Historical trends and forecasts
- **Risk Distribution**: Statistical analysis charts
- **Correlation Matrix**: Feature relationship analysis
- **Gauge Charts**: Real-time risk scores

## 🚨 Alert System

### Alert Levels
- **🔴 Critical**: Immediate action required (80-100% risk)
- **🟠 High**: Urgent attention needed (60-80% risk)
- **🟡 Medium**: Monitor closely (40-60% risk)
- **🟢 Low**: Routine monitoring (0-40% risk)

### Notification Methods
- Dashboard alerts
- Email notifications (configurable)
- SMS alerts (with API integration)
- Report generation

## 📋 Report Generation

### Available Reports
1. **Risk Assessment Report**: Comprehensive PDF analysis
2. **Alert Summary**: Active alerts and recommendations
3. **Data Export**: CSV/Excel format downloads
4. **JSON Export**: API-compatible data format

### Custom Reports
```python
from modules.report_generator import ReportGenerator
generator = ReportGenerator()

# Generate risk assessment report
pdf_data = generator.generate_risk_assessment_report(
    risk_data, regional_stats, alert_summary
)
```

## 🔌 API Integration

### Weather APIs
- OpenWeatherMap
- NOAA Weather Service
- Custom weather station APIs

### Satellite Data
- NASA Earth Data
- ESA Copernicus
- Custom satellite imagery APIs

### Social Media
- Twitter API (for disaster monitoring)
- News feed APIs
- Custom social media scrapers

## 🛡️ Security & Privacy

### Data Protection
- No persistent storage of sensitive data
- Configurable data retention policies
- Secure API key management

### Privacy Considerations
- Anonymized location data options
- GDPR compliance features
- User consent management

## 🚀 Deployment Options

### Local Deployment
```bash
streamlit run app.py --server.port 8501
```

### Cloud Deployment
- **Streamlit Cloud**: Direct GitHub integration
- **Heroku**: Container-based deployment
- **AWS/GCP**: Scalable cloud infrastructure
- **Docker**: Containerized deployment

### Docker Deployment
```dockerfile
FROM python:3.9-slim
COPY . /app
WORKDIR /app
RUN pip install -r requirements.txt
EXPOSE 8501
CMD ["streamlit", "run", "app.py"]
```

## 🤝 Contributing

### Development Setup
1. Fork the repository
2. Create a feature branch
3. Install development dependencies
4. Make changes and test thoroughly
5. Submit a pull request

### Code Standards
- Follow PEP 8 style guidelines
- Add docstrings to all functions
- Include unit tests for new features
- Update documentation as needed

## 📚 Documentation

### API Documentation
- Module-level documentation in each file
- Function docstrings with parameter descriptions
- Type hints for better code clarity

### User Guides
- Dashboard navigation guide
- Data upload instructions
- Alert configuration tutorial
- Report generation walkthrough

## 🐛 Troubleshooting

### Common Issues

#### Installation Problems
```bash
# If you encounter package conflicts
pip install --upgrade pip
pip install -r requirements.txt --force-reinstall
```

#### Memory Issues
- Reduce batch sizes for large datasets
- Use data sampling for initial testing
- Monitor system resources during processing

#### Model Training Issues
- Ensure sufficient data for training
- Check data quality and preprocessing
- Adjust model parameters if needed

### Performance Optimization
- Use data caching for repeated operations
- Implement lazy loading for large datasets
- Optimize visualization rendering

## 📞 Support

### Getting Help
- Check the troubleshooting section
- Review module documentation
- Create GitHub issues for bugs
- Contact the development team

### Feature Requests
- Submit enhancement proposals
- Participate in community discussions
- Contribute to development roadmap

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **Streamlit**: For the amazing web framework
- **Plotly**: For interactive visualizations
- **Scikit-learn**: For machine learning capabilities
- **TensorFlow**: For deep learning models
- **OpenCV**: For computer vision features
- **NLTK**: For natural language processing

## 🔮 Future Enhancements

### Planned Features
- **Real-time Data Streaming**: Live data integration
- **Mobile App**: Companion mobile application
- **Advanced ML Models**: Deep learning improvements
- **Multi-language Support**: Internationalization
- **Enhanced APIs**: RESTful API endpoints
- **Blockchain Integration**: Immutable alert records

### Roadmap
- **Q1 2024**: Enhanced visualization features
- **Q2 2024**: Mobile application development
- **Q3 2024**: Advanced ML model integration
- **Q4 2024**: Enterprise deployment features

---

## 🚀 Quick Start Example

```python
# Import required modules
from modules.data_processor import DataProcessor
from modules.ml_models import MLModels
from modules.risk_analyzer import RiskAnalyzer

# Initialize components
processor = DataProcessor()
ml_models = MLModels()
risk_analyzer = RiskAnalyzer()

# Generate sample data
weather_data = processor.generate_sample_data('weather', days=365)

# Train a model
ml_models.train_lstm_forecast(weather_data, 'temperature', epochs=10)

# Analyze risks
risk_data = risk_analyzer.calculate_composite_risk(weather_data)

# View results
print(f"Average risk score: {risk_data['composite_risk'].mean():.2f}%")
```

Start exploring the Climate Risk & Disaster Management System today! 🌍✨
