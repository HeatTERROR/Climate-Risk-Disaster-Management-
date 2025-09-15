import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from scipy.spatial.distance import cdist
from sklearn.cluster import DBSCAN
import streamlit as st

# Geospatial operations will use basic pandas and numpy operations
GEOPANDAS_AVAILABLE = False

class RiskAnalyzer:
    """Analyzes climate risks and generates risk assessments"""
    
    def __init__(self):
        self.risk_thresholds = {
            'flood': {
                'low': 30,
                'medium': 60,
                'high': 80
            },
            'drought': {
                'low': 25,
                'medium': 50,
                'high': 75
            },
            'wildfire': {
                'low': 40,
                'medium': 70,
                'high': 85
            },
            'hurricane': {
                'low': 35,
                'medium': 65,
                'high': 80
            }
        }
        
        self.vulnerability_factors = {
            'population_density': 0.25,
            'infrastructure_age': 0.20,
            'economic_status': 0.15,
            'elevation': 0.15,
            'distance_to_water': 0.10,
            'vegetation_cover': 0.10,
            'historical_events': 0.05
        }
    
    def calculate_flood_risk(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate flood risk based on multiple factors"""
        df_risk = df.copy()
        
        # Precipitation risk (higher precipitation = higher flood risk)
        if 'precipitation' in df.columns:
            precip_risk = np.clip((df['precipitation'] - df['precipitation'].mean()) / df['precipitation'].std() * 20 + 50, 0, 100)
        else:
            precip_risk = np.random.uniform(20, 80, len(df))
        
        # River level risk (if available)
        if 'water_level' in df.columns:
            water_risk = np.clip((df['water_level'] - df['water_level'].mean()) / df['water_level'].std() * 25 + 50, 0, 100)
        else:
            water_risk = np.random.uniform(15, 70, len(df))
        
        # Soil moisture risk (saturated soil increases flood risk)
        if 'moisture_content' in df.columns:
            soil_risk = np.clip((df['moisture_content'] - 30) * 2, 0, 100)
        else:
            soil_risk = np.random.uniform(10, 60, len(df))
        
        # Topographic risk (lower elevation = higher risk)
        if 'elevation' in df.columns:
            topo_risk = np.clip(100 - (df['elevation'] - df['elevation'].min()) / (df['elevation'].max() - df['elevation'].min()) * 80, 0, 100)
        else:
            topo_risk = np.random.uniform(20, 70, len(df))
        
        # Combine risks with weights
        df_risk['flood_risk'] = (
            0.35 * precip_risk +
            0.25 * water_risk +
            0.20 * soil_risk +
            0.20 * topo_risk
        )
        
        df_risk['flood_level'] = pd.cut(
            df_risk['flood_risk'],
            bins=[0, self.risk_thresholds['flood']['low'], 
                  self.risk_thresholds['flood']['medium'],
                  self.risk_thresholds['flood']['high'], 100],
            labels=['Very Low', 'Low', 'Medium', 'High']
        )
        
        return df_risk
    
    def calculate_drought_risk(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate drought risk based on multiple factors"""
        df_risk = df.copy()
        
        # Precipitation deficit (lower precipitation = higher drought risk)
        if 'precipitation' in df.columns:
            precip_deficit = np.clip(100 - (df['precipitation'] / df['precipitation'].mean()) * 50, 0, 100)
        else:
            precip_deficit = np.random.uniform(20, 80, len(df))
        
        # Temperature stress (higher temperature = higher drought risk)
        if 'temperature' in df.columns:
            temp_stress = np.clip((df['temperature'] - 25) * 3, 0, 100)
        else:
            temp_stress = np.random.uniform(15, 75, len(df))
        
        # Soil moisture deficit
        if 'moisture_content' in df.columns:
            moisture_deficit = np.clip(100 - df['moisture_content'] * 2, 0, 100)
        else:
            moisture_deficit = np.random.uniform(25, 85, len(df))
        
        # Vegetation stress (low NDVI = higher drought risk)
        if 'ndvi' in df.columns:
            veg_stress = np.clip(100 - df['ndvi'] * 150, 0, 100)
        else:
            veg_stress = np.random.uniform(20, 70, len(df))
        
        # Combine risks
        df_risk['drought_risk'] = (
            0.30 * precip_deficit +
            0.25 * temp_stress +
            0.25 * moisture_deficit +
            0.20 * veg_stress
        )
        
        df_risk['drought_level'] = pd.cut(
            df_risk['drought_risk'],
            bins=[0, self.risk_thresholds['drought']['low'],
                  self.risk_thresholds['drought']['medium'],
                  self.risk_thresholds['drought']['high'], 100],
            labels=['Very Low', 'Low', 'Medium', 'High']
        )
        
        return df_risk
    
    def calculate_wildfire_risk(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate wildfire risk based on multiple factors"""
        df_risk = df.copy()
        
        # Temperature risk (higher temperature = higher fire risk)
        if 'temperature' in df.columns:
            temp_risk = np.clip((df['temperature'] - 20) * 4, 0, 100)
        else:
            temp_risk = np.random.uniform(25, 85, len(df))
        
        # Humidity risk (lower humidity = higher fire risk)
        if 'humidity' in df.columns:
            humidity_risk = np.clip(100 - df['humidity'], 0, 100)
        else:
            humidity_risk = np.random.uniform(30, 80, len(df))
        
        # Wind risk (higher wind = higher fire spread risk)
        if 'wind_speed' in df.columns:
            wind_risk = np.clip(df['wind_speed'] * 8, 0, 100)
        else:
            wind_risk = np.random.uniform(20, 70, len(df))
        
        # Vegetation dryness (low moisture = higher fire risk)
        if 'moisture_content' in df.columns:
            dryness_risk = np.clip(100 - df['moisture_content'] * 2.5, 0, 100)
        else:
            dryness_risk = np.random.uniform(30, 90, len(df))
        
        # Combine risks
        df_risk['wildfire_risk'] = (
            0.25 * temp_risk +
            0.25 * humidity_risk +
            0.25 * wind_risk +
            0.25 * dryness_risk
        )
        
        df_risk['wildfire_level'] = pd.cut(
            df_risk['wildfire_risk'],
            bins=[0, self.risk_thresholds['wildfire']['low'],
                  self.risk_thresholds['wildfire']['medium'],
                  self.risk_thresholds['wildfire']['high'], 100],
            labels=['Very Low', 'Low', 'Medium', 'High']
        )
        
        return df_risk
    
    def calculate_hurricane_risk(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate hurricane/cyclone risk based on multiple factors"""
        df_risk = df.copy()
        
        # Sea surface temperature (higher SST = higher hurricane risk)
        if 'temperature' in df.columns:
            sst_risk = np.clip((df['temperature'] - 26) * 10, 0, 100)
        else:
            sst_risk = np.random.uniform(20, 80, len(df))
        
        # Atmospheric pressure (lower pressure = higher risk)
        if 'pressure' in df.columns:
            pressure_risk = np.clip(100 - (df['pressure'] - 980) * 2, 0, 100)
        else:
            pressure_risk = np.random.uniform(25, 75, len(df))
        
        # Wind shear (lower shear = higher hurricane development risk)
        if 'wind_speed' in df.columns:
            shear_risk = np.clip(100 - df['wind_speed'] * 5, 0, 100)
        else:
            shear_risk = np.random.uniform(30, 70, len(df))
        
        # Humidity (higher humidity = higher risk)
        if 'humidity' in df.columns:
            humidity_risk = np.clip(df['humidity'] - 20, 0, 100)
        else:
            humidity_risk = np.random.uniform(40, 90, len(df))
        
        # Combine risks
        df_risk['hurricane_risk'] = (
            0.30 * sst_risk +
            0.25 * pressure_risk +
            0.25 * shear_risk +
            0.20 * humidity_risk
        )
        
        df_risk['hurricane_level'] = pd.cut(
            df_risk['hurricane_risk'],
            bins=[0, self.risk_thresholds['hurricane']['low'],
                  self.risk_thresholds['hurricane']['medium'],
                  self.risk_thresholds['hurricane']['high'], 100],
            labels=['Very Low', 'Low', 'Medium', 'High']
        )
        
        return df_risk
    
    def calculate_composite_risk(self, df: pd.DataFrame, 
                               disaster_types: List[str] = None) -> pd.DataFrame:
        """Calculate composite risk score from multiple disaster types"""
        if disaster_types is None:
            disaster_types = ['flood', 'drought', 'wildfire', 'hurricane']
        
        df_composite = df.copy()
        
        # Calculate individual risks
        risk_columns = []
        for disaster in disaster_types:
            if disaster == 'flood':
                df_composite = self.calculate_flood_risk(df_composite)
                risk_columns.append('flood_risk')
            elif disaster == 'drought':
                df_composite = self.calculate_drought_risk(df_composite)
                risk_columns.append('drought_risk')
            elif disaster == 'wildfire':
                df_composite = self.calculate_wildfire_risk(df_composite)
                risk_columns.append('wildfire_risk')
            elif disaster == 'hurricane':
                df_composite = self.calculate_hurricane_risk(df_composite)
                risk_columns.append('hurricane_risk')
        
        # Calculate composite risk (maximum of individual risks)
        if risk_columns:
            df_composite['composite_risk'] = df_composite[risk_columns].max(axis=1)
            df_composite['dominant_risk'] = df_composite[risk_columns].idxmax(axis=1)
            df_composite['dominant_risk'] = df_composite['dominant_risk'].str.replace('_risk', '')
        
        return df_composite
    
    def identify_hotspots(self, df: pd.DataFrame, risk_column: str = 'composite_risk',
                         min_samples: int = 5, eps: float = 0.1) -> pd.DataFrame:
        """Identify risk hotspots using clustering"""
        if 'latitude' not in df.columns or 'longitude' not in df.columns:
            st.warning("Latitude and longitude columns required for hotspot analysis")
            return df
        
        # Prepare data for clustering
        coords = df[['latitude', 'longitude']].values
        risks = df[risk_column].values
        
        # Weight coordinates by risk level
        weighted_coords = coords * risks.reshape(-1, 1) / 100
        
        # Apply DBSCAN clustering
        clustering = DBSCAN(eps=eps, min_samples=min_samples).fit(weighted_coords)
        df['cluster'] = clustering.labels_
        
        # Identify high-risk clusters
        cluster_stats = df.groupby('cluster')[risk_column].agg(['mean', 'count']).reset_index()
        high_risk_clusters = cluster_stats[cluster_stats['mean'] > 70]['cluster'].tolist()
        
        df['is_hotspot'] = df['cluster'].isin(high_risk_clusters)
        
        return df
    
    def calculate_vulnerability_index(self, df: pd.DataFrame, 
                                    custom_factors: Dict[str, float] = None) -> pd.DataFrame:
        """Calculate vulnerability index based on socio-economic factors"""
        factors = custom_factors if custom_factors else self.vulnerability_factors
        df_vuln = df.copy()
        
        vulnerability_score = 0
        available_factors = 0
        
        for factor, weight in factors.items():
            if factor in df.columns:
                # Normalize factor to 0-1 scale
                normalized = (df[factor] - df[factor].min()) / (df[factor].max() - df[factor].min())
                vulnerability_score += weight * normalized
                available_factors += weight
        
        # Adjust for missing factors
        if available_factors > 0:
            df_vuln['vulnerability_index'] = (vulnerability_score / available_factors) * 100
        else:
            df_vuln['vulnerability_index'] = 50  # Default medium vulnerability
        
        df_vuln['vulnerability_level'] = pd.cut(
            df_vuln['vulnerability_index'],
            bins=[0, 25, 50, 75, 100],
            labels=['Low', 'Medium', 'High', 'Very High']
        )
        
        return df_vuln
    
    def assess_regional_risk(self, df: pd.DataFrame, region_column: str = 'region') -> Dict:
        """Assess risk levels by region"""
        if region_column not in df.columns:
            st.warning(f"Region column '{region_column}' not found")
            return {}
        
        regional_stats = {}
        
        for region in df[region_column].unique():
            region_data = df[df[region_column] == region]
            
            risk_columns = [col for col in region_data.columns if col.endswith('_risk')]
            
            regional_stats[region] = {
                'total_locations': len(region_data),
                'avg_composite_risk': region_data.get('composite_risk', pd.Series([0])).mean(),
                'high_risk_locations': len(region_data[region_data.get('composite_risk', pd.Series([0])) > 70]),
                'dominant_risks': region_data.get('dominant_risk', pd.Series(['unknown'])).value_counts().to_dict()
            }
            
            # Calculate individual risk averages
            for col in risk_columns:
                risk_type = col.replace('_risk', '')
                regional_stats[region][f'avg_{risk_type}_risk'] = region_data[col].mean()
        
        return regional_stats
    
    def generate_risk_recommendations(self, risk_level: str, risk_type: str, 
                                    region: str = None) -> List[str]:
        """Generate actionable recommendations based on risk assessment"""
        recommendations = []
        
        base_recommendations = {
            'flood': {
                'High': [
                    "Implement flood barriers and drainage systems",
                    "Establish early warning systems for residents",
                    "Develop evacuation routes and emergency shelters",
                    "Restrict development in flood-prone areas",
                    "Improve stormwater management infrastructure"
                ],
                'Medium': [
                    "Monitor water levels and weather conditions closely",
                    "Prepare emergency response plans",
                    "Educate residents about flood risks and safety measures",
                    "Maintain drainage systems and clear debris"
                ],
                'Low': [
                    "Continue regular monitoring of precipitation patterns",
                    "Maintain existing flood protection infrastructure"
                ]
            },
            'drought': {
                'High': [
                    "Implement water conservation measures immediately",
                    "Develop alternative water sources",
                    "Restrict non-essential water usage",
                    "Support drought-resistant agriculture practices",
                    "Establish water storage and distribution systems"
                ],
                'Medium': [
                    "Monitor water reserves and usage patterns",
                    "Promote water-efficient technologies",
                    "Prepare drought contingency plans",
                    "Educate public about water conservation"
                ],
                'Low': [
                    "Continue monitoring precipitation and water levels",
                    "Maintain water infrastructure"
                ]
            },
            'wildfire': {
                'High': [
                    "Create defensible space around structures",
                    "Implement fire breaks and fuel reduction programs",
                    "Establish evacuation plans and routes",
                    "Deploy fire suppression resources",
                    "Restrict outdoor burning and activities"
                ],
                'Medium': [
                    "Monitor fire weather conditions",
                    "Maintain vegetation management programs",
                    "Prepare firefighting equipment and personnel",
                    "Educate residents about fire safety"
                ],
                'Low': [
                    "Continue routine fire prevention measures",
                    "Monitor weather conditions for changes"
                ]
            },
            'hurricane': {
                'High': [
                    "Issue evacuation orders for vulnerable areas",
                    "Secure or remove loose objects and debris",
                    "Stock emergency supplies and medical resources",
                    "Activate emergency response centers",
                    "Coordinate with regional disaster management"
                ],
                'Medium': [
                    "Monitor storm development and track",
                    "Prepare evacuation plans and routes",
                    "Issue weather warnings to residents",
                    "Check and secure infrastructure"
                ],
                'Low': [
                    "Continue monitoring weather systems",
                    "Maintain emergency preparedness plans"
                ]
            }
        }
        
        if risk_type in base_recommendations and risk_level in base_recommendations[risk_type]:
            recommendations.extend(base_recommendations[risk_type][risk_level])
        
        return recommendations
