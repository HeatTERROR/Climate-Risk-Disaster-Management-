import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import streamlit as st
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class RiskAnalysis:
    """Comprehensive risk analysis for climate and disaster management"""
    
    def __init__(self):
        self.risk_factors = self._initialize_risk_factors()
        self.vulnerability_matrix = self._initialize_vulnerability_matrix()
        
    def _initialize_risk_factors(self) -> Dict:
        """Initialize risk factors for different disaster types"""
        return {
            'flood': {
                'precipitation': 0.4,
                'elevation': 0.3,
                'drainage': 0.2,
                'urbanization': 0.1
            },
            'drought': {
                'precipitation': 0.5,
                'temperature': 0.3,
                'soil_moisture': 0.2
            },
            'wildfire': {
                'temperature': 0.3,
                'humidity': 0.25,
                'wind_speed': 0.25,
                'vegetation': 0.2
            },
            'cyclone': {
                'sea_surface_temp': 0.4,
                'wind_patterns': 0.3,
                'pressure': 0.3
            },
            'heatwave': {
                'temperature': 0.6,
                'humidity': 0.2,
                'duration': 0.2
            }
        }
    
    def _initialize_vulnerability_matrix(self) -> Dict:
        """Initialize vulnerability factors by region type"""
        return {
            'coastal': {
                'flood': 0.8,
                'cyclone': 0.9,
                'sea_level_rise': 0.9,
                'drought': 0.3,
                'wildfire': 0.4
            },
            'urban': {
                'flood': 0.7,
                'heatwave': 0.8,
                'air_pollution': 0.9,
                'drought': 0.4,
                'wildfire': 0.3
            },
            'rural': {
                'drought': 0.8,
                'wildfire': 0.7,
                'flood': 0.6,
                'heatwave': 0.6,
                'cyclone': 0.5
            },
            'mountainous': {
                'landslide': 0.9,
                'flood': 0.7,
                'wildfire': 0.8,
                'earthquake': 0.6,
                'avalanche': 0.8
            }
        }
    
    def calculate_composite_risk(self, region_data: Dict) -> Dict:
        """Calculate composite risk score for a region"""
        
        region_type = region_data.get('type', 'urban')
        climate_data = region_data.get('climate', {})
        
        risk_scores = {}
        
        # Get vulnerability factors for region type
        vulnerabilities = self.vulnerability_matrix.get(region_type, self.vulnerability_matrix['urban'])
        
        for disaster_type in ['flood', 'drought', 'wildfire', 'cyclone', 'heatwave']:
            base_vulnerability = vulnerabilities.get(disaster_type, 0.5)
            
            # Calculate climate-based risk
            climate_risk = self._calculate_climate_risk(disaster_type, climate_data)
            
            # Combine vulnerability and climate risk
            composite_risk = (base_vulnerability * 0.6) + (climate_risk * 0.4)
            risk_scores[disaster_type] = min(1.0, composite_risk)
        
        return risk_scores
    
    def _calculate_climate_risk(self, disaster_type: str, climate_data: Dict) -> float:
        """Calculate climate-based risk for specific disaster type"""
        
        if disaster_type not in self.risk_factors:
            return 0.5  # Default moderate risk
        
        factors = self.risk_factors[disaster_type]
        risk_score = 0.0
        
        for factor, weight in factors.items():
            factor_value = climate_data.get(factor, 0.5)  # Default to moderate
            risk_score += factor_value * weight
        
        return min(1.0, risk_score)
    
    def assess_population_vulnerability(self, population_data: Dict) -> Dict:
        """Assess population vulnerability factors"""
        
        vulnerability_score = 0.0
        factors = {}
        
        # Age demographics
        elderly_ratio = population_data.get('elderly_percentage', 15) / 100
        children_ratio = population_data.get('children_percentage', 20) / 100
        age_vulnerability = (elderly_ratio * 0.7) + (children_ratio * 0.3)
        factors['age_vulnerability'] = age_vulnerability
        
        # Socioeconomic factors
        poverty_rate = population_data.get('poverty_rate', 20) / 100
        education_level = 1 - (population_data.get('education_index', 70) / 100)
        socioeconomic_vulnerability = (poverty_rate * 0.6) + (education_level * 0.4)
        factors['socioeconomic_vulnerability'] = socioeconomic_vulnerability
        
        # Infrastructure quality
        infrastructure_quality = 1 - (population_data.get('infrastructure_index', 70) / 100)
        factors['infrastructure_vulnerability'] = infrastructure_quality
        
        # Healthcare capacity
        healthcare_capacity = 1 - (population_data.get('healthcare_index', 60) / 100)
        factors['healthcare_vulnerability'] = healthcare_capacity
        
        # Calculate overall vulnerability
        vulnerability_score = np.mean(list(factors.values()))
        
        return {
            'overall_vulnerability': vulnerability_score,
            'factors': factors,
            'risk_level': self._categorize_risk_level(vulnerability_score)
        }
    
    def _categorize_risk_level(self, score: float) -> str:
        """Categorize risk level based on score"""
        if score >= 0.8:
            return 'Critical'
        elif score >= 0.6:
            return 'High'
        elif score >= 0.4:
            return 'Medium'
        else:
            return 'Low'
    
    def generate_risk_matrix(self, regions: List[Dict]) -> pd.DataFrame:
        """Generate risk matrix for multiple regions"""
        
        risk_data = []
        
        for region in regions:
            region_name = region.get('name', 'Unknown')
            risk_scores = self.calculate_composite_risk(region)
            
            risk_row = {'Region': region_name}
            risk_row.update({f'{disaster}_risk': score for disaster, score in risk_scores.items()})
            
            # Calculate overall risk
            overall_risk = np.mean(list(risk_scores.values()))
            risk_row['overall_risk'] = overall_risk
            risk_row['risk_category'] = self._categorize_risk_level(overall_risk)
            
            risk_data.append(risk_row)
        
        return pd.DataFrame(risk_data)
    
    def identify_hotspots(self, risk_matrix: pd.DataFrame, threshold: float = 0.7) -> List[Dict]:
        """Identify high-risk hotspots"""
        
        hotspots = []
        
        for _, row in risk_matrix.iterrows():
            if row['overall_risk'] >= threshold:
                hotspot = {
                    'region': row['Region'],
                    'overall_risk': row['overall_risk'],
                    'risk_category': row['risk_category'],
                    'primary_threats': []
                }
                
                # Identify primary threats
                disaster_columns = [col for col in risk_matrix.columns if col.endswith('_risk') and col != 'overall_risk']
                for col in disaster_columns:
                    if row[col] >= threshold:
                        disaster_type = col.replace('_risk', '')
                        hotspot['primary_threats'].append({
                            'type': disaster_type,
                            'risk_level': row[col]
                        })
                
                hotspots.append(hotspot)
        
        return sorted(hotspots, key=lambda x: x['overall_risk'], reverse=True)
    
    def generate_mitigation_strategies(self, risk_assessment: Dict) -> List[Dict]:
        """Generate mitigation strategies based on risk assessment"""
        
        strategies = []
        
        # Infrastructure strategies
        if risk_assessment.get('infrastructure_vulnerability', 0) > 0.6:
            strategies.append({
                'category': 'Infrastructure',
                'priority': 'High',
                'action': 'Upgrade critical infrastructure',
                'description': 'Strengthen buildings, improve drainage systems, and enhance communication networks',
                'timeline': '2-5 years',
                'cost_estimate': 'High'
            })
        
        # Early warning systems
        strategies.append({
            'category': 'Early Warning',
            'priority': 'High',
            'action': 'Implement advanced warning systems',
            'description': 'Deploy weather monitoring stations and alert systems',
            'timeline': '6-12 months',
            'cost_estimate': 'Medium'
        })
        
        # Community preparedness
        if risk_assessment.get('socioeconomic_vulnerability', 0) > 0.5:
            strategies.append({
                'category': 'Community Preparedness',
                'priority': 'Medium',
                'action': 'Conduct community training programs',
                'description': 'Educate residents on disaster preparedness and response',
                'timeline': '3-6 months',
                'cost_estimate': 'Low'
            })
        
        # Healthcare strengthening
        if risk_assessment.get('healthcare_vulnerability', 0) > 0.6:
            strategies.append({
                'category': 'Healthcare',
                'priority': 'High',
                'action': 'Strengthen healthcare capacity',
                'description': 'Increase medical supplies, train personnel, and improve facilities',
                'timeline': '1-2 years',
                'cost_estimate': 'High'
            })
        
        return strategies
    
    def calculate_economic_impact(self, risk_scores: Dict, economic_data: Dict) -> Dict:
        """Calculate potential economic impact of disasters"""
        
        gdp = economic_data.get('gdp', 1000000)  # Default GDP
        population = economic_data.get('population', 100000)  # Default population
        
        impact_estimates = {}
        
        # Economic impact factors by disaster type
        impact_factors = {
            'flood': 0.15,      # 15% GDP impact for severe flood
            'drought': 0.12,    # 12% GDP impact for severe drought
            'wildfire': 0.08,   # 8% GDP impact for severe wildfire
            'cyclone': 0.20,    # 20% GDP impact for severe cyclone
            'heatwave': 0.05    # 5% GDP impact for severe heatwave
        }
        
        total_economic_risk = 0
        
        for disaster, risk_score in risk_scores.items():
            if disaster in impact_factors:
                potential_loss = gdp * impact_factors[disaster] * risk_score
                impact_estimates[disaster] = {
                    'potential_loss': potential_loss,
                    'per_capita_impact': potential_loss / population,
                    'probability': risk_score
                }
                total_economic_risk += potential_loss * risk_score
        
        return {
            'disaster_impacts': impact_estimates,
            'total_expected_loss': total_economic_risk,
            'risk_as_gdp_percentage': (total_economic_risk / gdp) * 100
        }
    
    def generate_sample_region_data(self) -> List[Dict]:
        """Generate sample region data for demonstration"""
        
        return [
            {
                'name': 'Mumbai Coastal',
                'type': 'coastal',
                'climate': {
                    'precipitation': 0.8,
                    'temperature': 0.7,
                    'humidity': 0.8,
                    'sea_surface_temp': 0.7
                },
                'population': {
                    'elderly_percentage': 12,
                    'children_percentage': 25,
                    'poverty_rate': 30,
                    'education_index': 75,
                    'infrastructure_index': 65,
                    'healthcare_index': 70
                },
                'economic': {
                    'gdp': 50000000000,
                    'population': 12500000
                }
            },
            {
                'name': 'Delhi Urban',
                'type': 'urban',
                'climate': {
                    'precipitation': 0.4,
                    'temperature': 0.8,
                    'humidity': 0.6,
                    'wind_speed': 0.5
                },
                'population': {
                    'elderly_percentage': 8,
                    'children_percentage': 22,
                    'poverty_rate': 25,
                    'education_index': 80,
                    'infrastructure_index': 75,
                    'healthcare_index': 75
                },
                'economic': {
                    'gdp': 75000000000,
                    'population': 30000000
                }
            },
            {
                'name': 'Punjab Rural',
                'type': 'rural',
                'climate': {
                    'precipitation': 0.3,
                    'temperature': 0.7,
                    'soil_moisture': 0.3,
                    'vegetation': 0.6
                },
                'population': {
                    'elderly_percentage': 15,
                    'children_percentage': 30,
                    'poverty_rate': 35,
                    'education_index': 60,
                    'infrastructure_index': 50,
                    'healthcare_index': 45
                },
                'economic': {
                    'gdp': 5000000000,
                    'population': 2500000
                }
            }
        ]
