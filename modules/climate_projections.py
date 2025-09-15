import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

class ClimateProjections:
    """Advanced climate change projections and future scenario modeling"""
    
    def __init__(self):
        self.projection_scenarios = {
            'RCP2.6': {'temp_increase': 1.5, 'description': 'Best case - Strong mitigation'},
            'RCP4.5': {'temp_increase': 2.5, 'description': 'Moderate mitigation'},
            'RCP6.0': {'temp_increase': 3.0, 'description': 'Limited mitigation'},
            'RCP8.5': {'temp_increase': 4.5, 'description': 'Worst case - No mitigation'}
        }
        
        self.climate_impacts = {
            'temperature': {
                'low': 'Minimal temperature increase',
                'medium': 'Moderate warming with seasonal shifts',
                'high': 'Severe warming affecting agriculture and health'
            },
            'precipitation': {
                'low': 'Slight changes in rainfall patterns',
                'medium': 'Moderate changes with increased variability',
                'high': 'Extreme changes with frequent droughts and floods'
            },
            'sea_level': {
                'low': 'Minor coastal impacts',
                'medium': 'Moderate coastal flooding risk',
                'high': 'Severe coastal inundation and displacement'
            }
        }
    
    def generate_temperature_projections(self, location: str, scenario: str = 'RCP4.5', 
                                       years: int = 80) -> pd.DataFrame:
        """Generate temperature projections for 2025-2100"""
        base_year = 2025
        projection_years = list(range(base_year, base_year + years))
        
        # Get baseline temperature for location
        baseline_temp = self._get_baseline_temperature(location)
        temp_increase = self.projection_scenarios[scenario]['temp_increase']
        
        # Generate projections with realistic variability
        projections = []
        for i, year in enumerate(projection_years):
            # Linear warming trend with variability
            warming = (temp_increase * i / years) + np.random.normal(0, 0.3)
            projected_temp = baseline_temp + warming
            
            # Add seasonal variation
            seasonal_data = []
            for month in range(1, 13):
                seasonal_factor = 5 * np.sin((month - 1) * 2 * np.pi / 12)
                monthly_temp = projected_temp + seasonal_factor + np.random.normal(0, 1)
                
                seasonal_data.append({
                    'year': year,
                    'month': month,
                    'temperature': round(monthly_temp, 2),
                    'scenario': scenario,
                    'location': location
                })
            
            projections.extend(seasonal_data)
        
        return pd.DataFrame(projections)
    
    def generate_precipitation_projections(self, location: str, scenario: str = 'RCP4.5',
                                         years: int = 80) -> pd.DataFrame:
        """Generate precipitation projections with climate change impacts"""
        base_year = 2025
        projection_years = list(range(base_year, base_year + years))
        
        # Baseline precipitation patterns
        baseline_precip = self._get_baseline_precipitation(location)
        
        # Climate change impact on precipitation
        precip_change_factor = {
            'RCP2.6': 0.05,
            'RCP4.5': 0.10,
            'RCP6.0': 0.15,
            'RCP8.5': 0.25
        }[scenario]
        
        projections = []
        for i, year in enumerate(projection_years):
            # Increasing variability over time
            variability_increase = 1 + (precip_change_factor * i / years)
            
            for month in range(1, 13):
                # Seasonal precipitation patterns
                if location.lower() in ['india', 'bangladesh', 'myanmar']:
                    # Monsoon pattern
                    if month in [6, 7, 8, 9]:  # Monsoon months
                        base_monthly = baseline_precip * 0.4
                    else:
                        base_monthly = baseline_precip * 0.1
                else:
                    # More uniform distribution
                    base_monthly = baseline_precip / 12
                
                # Apply climate change effects
                projected_precip = base_monthly * variability_increase * (1 + np.random.normal(0, 0.3))
                projected_precip = max(0, projected_precip)  # No negative precipitation
                
                projections.append({
                    'year': year,
                    'month': month,
                    'precipitation': round(projected_precip, 2),
                    'scenario': scenario,
                    'location': location
                })
        
        return pd.DataFrame(projections)
    
    def calculate_extreme_events_probability(self, location: str, scenario: str = 'RCP4.5') -> Dict:
        """Calculate probability of extreme weather events under climate change"""
        
        # Base probabilities (current climate)
        base_probabilities = {
            'heatwave': 0.15,
            'drought': 0.12,
            'extreme_precipitation': 0.10,
            'cyclone': 0.08 if self._is_coastal(location) else 0.02,
            'wildfire': 0.06,
            'flood': 0.14
        }
        
        # Climate change multipliers by scenario
        multipliers = {
            'RCP2.6': {'heatwave': 1.2, 'drought': 1.1, 'extreme_precipitation': 1.15, 
                      'cyclone': 1.1, 'wildfire': 1.2, 'flood': 1.1},
            'RCP4.5': {'heatwave': 1.8, 'drought': 1.4, 'extreme_precipitation': 1.3, 
                      'cyclone': 1.3, 'wildfire': 1.6, 'flood': 1.3},
            'RCP6.0': {'heatwave': 2.2, 'drought': 1.7, 'extreme_precipitation': 1.5, 
                      'cyclone': 1.5, 'wildfire': 2.0, 'flood': 1.5},
            'RCP8.5': {'heatwave': 3.0, 'drought': 2.2, 'extreme_precipitation': 1.8, 
                      'cyclone': 1.8, 'wildfire': 2.8, 'flood': 1.8}
        }
        
        projected_probabilities = {}
        for event, base_prob in base_probabilities.items():
            multiplier = multipliers[scenario][event]
            projected_prob = min(base_prob * multiplier, 0.95)  # Cap at 95%
            
            projected_probabilities[event] = {
                'current_probability': base_prob,
                'projected_probability': projected_prob,
                'increase_factor': multiplier,
                'risk_level': self._categorize_risk(projected_prob)
            }
        
        return projected_probabilities
    
    def generate_sea_level_projections(self, location: str, scenario: str = 'RCP4.5') -> Dict:
        """Generate sea level rise projections for coastal areas"""
        if not self._is_coastal(location):
            return {'applicable': False, 'reason': 'Location is not coastal'}
        
        # Sea level rise projections by 2100 (in meters)
        slr_projections = {
            'RCP2.6': 0.43,
            'RCP4.5': 0.84,
            'RCP6.0': 1.01,
            'RCP8.5': 1.40
        }
        
        base_year = 2025
        years = list(range(base_year, 2101))
        total_rise = slr_projections[scenario]
        
        projections = []
        for i, year in enumerate(years):
            # Non-linear sea level rise (accelerating)
            progress = i / len(years)
            rise = total_rise * (progress ** 1.5)  # Accelerating curve
            
            projections.append({
                'year': year,
                'sea_level_rise_m': round(rise, 3),
                'scenario': scenario,
                'location': location
            })
        
        return {
            'applicable': True,
            'projections': pd.DataFrame(projections),
            'total_rise_2100': total_rise,
            'affected_area_km2': self._estimate_affected_coastal_area(location, total_rise),
            'population_at_risk': self._estimate_population_at_risk(location, total_rise)
        }
    
    def calculate_agricultural_impact(self, location: str, scenario: str = 'RCP4.5') -> Dict:
        """Calculate climate change impacts on agriculture"""
        
        # Temperature and precipitation changes
        temp_change = self.projection_scenarios[scenario]['temp_increase']
        
        # Crop yield impacts (percentage change by 2050)
        crop_impacts = {
            'rice': -10 - (temp_change * 3),
            'wheat': -6 - (temp_change * 2.5),
            'maize': -7 - (temp_change * 2.8),
            'soybean': -11 - (temp_change * 3.2),
            'cotton': -8 - (temp_change * 2.2)
        }
        
        # Water stress impact
        water_stress_multiplier = 1 + (temp_change * 0.15)
        
        agricultural_impacts = {}
        for crop, base_impact in crop_impacts.items():
            total_impact = base_impact * water_stress_multiplier
            
            agricultural_impacts[crop] = {
                'yield_change_percent': round(total_impact, 1),
                'water_requirement_change': round((water_stress_multiplier - 1) * 100, 1),
                'adaptation_urgency': self._categorize_adaptation_urgency(abs(total_impact))
            }
        
        return {
            'crop_impacts': agricultural_impacts,
            'overall_food_security_risk': self._assess_food_security_risk(agricultural_impacts),
            'recommended_adaptations': self._get_agricultural_adaptations(scenario)
        }
    
    def generate_economic_impact_projections(self, location: str, scenario: str = 'RCP4.5') -> Dict:
        """Calculate economic impacts of climate change"""
        
        # GDP impact estimates (% loss by 2100)
        gdp_impacts = {
            'RCP2.6': -2.3,
            'RCP4.5': -10.5,
            'RCP6.0': -13.8,
            'RCP8.5': -23.0
        }
        
        base_gdp_impact = gdp_impacts[scenario]
        
        # Sector-specific impacts
        sector_impacts = {
            'agriculture': base_gdp_impact * 1.5,
            'tourism': base_gdp_impact * 1.2,
            'manufacturing': base_gdp_impact * 0.8,
            'services': base_gdp_impact * 0.6,
            'energy': base_gdp_impact * 1.3,
            'infrastructure': base_gdp_impact * 2.0
        }
        
        # Adaptation costs (% of GDP annually)
        adaptation_costs = {
            'RCP2.6': 0.5,
            'RCP4.5': 1.2,
            'RCP6.0': 1.8,
            'RCP8.5': 2.8
        }
        
        return {
            'total_gdp_impact_2100': base_gdp_impact,
            'sector_impacts': sector_impacts,
            'annual_adaptation_cost_percent_gdp': adaptation_costs[scenario],
            'cost_benefit_ratio': abs(base_gdp_impact) / adaptation_costs[scenario],
            'economic_risk_level': self._categorize_economic_risk(abs(base_gdp_impact))
        }
    
    def _get_baseline_temperature(self, location: str) -> float:
        """Get baseline temperature for location"""
        # Simplified temperature mapping
        temp_mapping = {
            'india': 26, 'china': 14, 'usa': 12, 'brazil': 25,
            'australia': 22, 'russia': -5, 'canada': 3,
            'tropical': 27, 'temperate': 15, 'arctic': -10
        }
        
        for key, temp in temp_mapping.items():
            if key in location.lower():
                return temp
        
        return 20  # Default moderate temperature
    
    def _get_baseline_precipitation(self, location: str) -> float:
        """Get baseline annual precipitation for location"""
        # Annual precipitation in mm
        precip_mapping = {
            'india': 1200, 'china': 645, 'usa': 715, 'brazil': 1761,
            'australia': 534, 'russia': 460, 'canada': 537,
            'tropical': 1500, 'temperate': 800, 'arid': 250
        }
        
        for key, precip in precip_mapping.items():
            if key in location.lower():
                return precip
        
        return 800  # Default moderate precipitation
    
    def _is_coastal(self, location: str) -> bool:
        """Check if location is coastal"""
        coastal_indicators = ['coast', 'beach', 'port', 'bay', 'island', 'mumbai', 'chennai', 
                            'kolkata', 'miami', 'sydney', 'tokyo', 'singapore']
        return any(indicator in location.lower() for indicator in coastal_indicators)
    
    def _categorize_risk(self, probability: float) -> str:
        """Categorize risk level based on probability"""
        if probability < 0.2:
            return 'Low'
        elif probability < 0.4:
            return 'Medium'
        elif probability < 0.6:
            return 'High'
        else:
            return 'Very High'
    
    def _categorize_adaptation_urgency(self, impact_magnitude: float) -> str:
        """Categorize adaptation urgency based on impact magnitude"""
        if impact_magnitude < 5:
            return 'Low'
        elif impact_magnitude < 15:
            return 'Medium'
        elif impact_magnitude < 25:
            return 'High'
        else:
            return 'Critical'
    
    def _assess_food_security_risk(self, crop_impacts: Dict) -> str:
        """Assess overall food security risk"""
        avg_impact = np.mean([abs(crop['yield_change_percent']) for crop in crop_impacts.values()])
        
        if avg_impact < 5:
            return 'Low Risk'
        elif avg_impact < 15:
            return 'Medium Risk'
        elif avg_impact < 25:
            return 'High Risk'
        else:
            return 'Critical Risk'
    
    def _get_agricultural_adaptations(self, scenario: str) -> List[str]:
        """Get recommended agricultural adaptations"""
        base_adaptations = [
            'Develop drought-resistant crop varieties',
            'Improve irrigation efficiency',
            'Implement soil conservation practices',
            'Diversify crop rotations'
        ]
        
        if scenario in ['RCP6.0', 'RCP8.5']:
            base_adaptations.extend([
                'Shift to climate-resilient crops',
                'Implement precision agriculture',
                'Develop climate-controlled growing facilities',
                'Establish seed banks for genetic diversity'
            ])
        
        return base_adaptations
    
    def _categorize_economic_risk(self, gdp_impact: float) -> str:
        """Categorize economic risk level"""
        if gdp_impact < 5:
            return 'Manageable'
        elif gdp_impact < 15:
            return 'Significant'
        elif gdp_impact < 25:
            return 'Severe'
        else:
            return 'Catastrophic'
    
    def _estimate_affected_coastal_area(self, location: str, sea_level_rise: float) -> float:
        """Estimate affected coastal area in km²"""
        # Simplified estimation based on location and sea level rise
        base_vulnerability = {
            'mumbai': 500, 'chennai': 300, 'kolkata': 400,
            'miami': 200, 'sydney': 150, 'tokyo': 600
        }
        
        base_area = base_vulnerability.get(location.lower(), 100)
        return round(base_area * sea_level_rise * 2, 1)
    
    def _estimate_population_at_risk(self, location: str, sea_level_rise: float) -> int:
        """Estimate population at risk from sea level rise"""
        # Population density estimates for coastal areas
        coastal_density = {
            'mumbai': 20000, 'chennai': 15000, 'kolkata': 18000,
            'miami': 5000, 'sydney': 3000, 'tokyo': 25000
        }
        
        density = coastal_density.get(location.lower(), 1000)
        affected_area = self._estimate_affected_coastal_area(location, sea_level_rise)
        
        return int(affected_area * density)
