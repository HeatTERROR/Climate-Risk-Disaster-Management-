import pandas as pd
import numpy as np
import requests
import json
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import streamlit as st

class GlobalDataManager:
    """Manages global climate data from multiple sources including IMD, NASA, NOAA"""
    
    def __init__(self):
        self.countries_data = self._initialize_countries_data()
        self.indian_states = self._initialize_indian_states()
        self.api_endpoints = {
            'openweather': 'http://api.openweathermap.org/data/2.5/',
            'nasa': 'https://power.larc.nasa.gov/api/temporal/daily/point',
            'noaa': 'https://www.ncdc.noaa.gov/cdo-web/api/v2/',
            'worldbank': 'https://climateknowledgeportal.worldbank.org/api/'
        }
    
    def _initialize_countries_data(self) -> Dict:
        """Initialize comprehensive country and region data"""
        return {
            'Asia': {
                'India': {
                    'code': 'IN',
                    'capital': 'New Delhi',
                    'coordinates': [20.5937, 78.9629],
                    'climate_zones': ['tropical', 'subtropical', 'temperate'],
                    'major_disasters': ['flood', 'drought', 'cyclone', 'heatwave']
                },
                'China': {
                    'code': 'CN',
                    'capital': 'Beijing',
                    'coordinates': [35.8617, 104.1954],
                    'climate_zones': ['temperate', 'subtropical', 'tropical'],
                    'major_disasters': ['flood', 'drought', 'earthquake', 'typhoon']
                },
                'Japan': {
                    'code': 'JP',
                    'capital': 'Tokyo',
                    'coordinates': [36.2048, 138.2529],
                    'climate_zones': ['temperate', 'subtropical'],
                    'major_disasters': ['earthquake', 'tsunami', 'typhoon', 'flood']
                },
                'Indonesia': {
                    'code': 'ID',
                    'capital': 'Jakarta',
                    'coordinates': [-0.7893, 113.9213],
                    'climate_zones': ['tropical'],
                    'major_disasters': ['earthquake', 'tsunami', 'volcano', 'flood']
                },
                'Bangladesh': {
                    'code': 'BD',
                    'capital': 'Dhaka',
                    'coordinates': [23.6850, 90.3563],
                    'climate_zones': ['tropical'],
                    'major_disasters': ['flood', 'cyclone', 'drought']
                }
            },
            'North America': {
                'United States': {
                    'code': 'US',
                    'capital': 'Washington D.C.',
                    'coordinates': [39.8283, -98.5795],
                    'climate_zones': ['temperate', 'subtropical', 'tropical', 'arctic'],
                    'major_disasters': ['hurricane', 'wildfire', 'tornado', 'flood']
                },
                'Canada': {
                    'code': 'CA',
                    'capital': 'Ottawa',
                    'coordinates': [56.1304, -106.3468],
                    'climate_zones': ['temperate', 'subarctic', 'arctic'],
                    'major_disasters': ['wildfire', 'flood', 'ice_storm', 'drought']
                },
                'Mexico': {
                    'code': 'MX',
                    'capital': 'Mexico City',
                    'coordinates': [23.6345, -102.5528],
                    'climate_zones': ['tropical', 'subtropical', 'temperate'],
                    'major_disasters': ['hurricane', 'earthquake', 'drought', 'flood']
                }
            },
            'Europe': {
                'Germany': {
                    'code': 'DE',
                    'capital': 'Berlin',
                    'coordinates': [51.1657, 10.4515],
                    'climate_zones': ['temperate'],
                    'major_disasters': ['flood', 'heatwave', 'storm']
                },
                'United Kingdom': {
                    'code': 'GB',
                    'capital': 'London',
                    'coordinates': [55.3781, -3.4360],
                    'climate_zones': ['temperate'],
                    'major_disasters': ['flood', 'storm', 'heatwave']
                },
                'France': {
                    'code': 'FR',
                    'capital': 'Paris',
                    'coordinates': [46.2276, 2.2137],
                    'climate_zones': ['temperate'],
                    'major_disasters': ['heatwave', 'flood', 'storm']
                }
            },
            'Africa': {
                'Nigeria': {
                    'code': 'NG',
                    'capital': 'Abuja',
                    'coordinates': [9.0820, 8.6753],
                    'climate_zones': ['tropical'],
                    'major_disasters': ['drought', 'flood', 'desertification']
                },
                'South Africa': {
                    'code': 'ZA',
                    'capital': 'Cape Town',
                    'coordinates': [-30.5595, 22.9375],
                    'climate_zones': ['subtropical', 'temperate'],
                    'major_disasters': ['drought', 'wildfire', 'flood']
                },
                'Kenya': {
                    'code': 'KE',
                    'capital': 'Nairobi',
                    'coordinates': [-0.0236, 37.9062],
                    'climate_zones': ['tropical', 'arid'],
                    'major_disasters': ['drought', 'flood', 'locust']
                }
            },
            'South America': {
                'Brazil': {
                    'code': 'BR',
                    'capital': 'Brasília',
                    'coordinates': [-14.2350, -51.9253],
                    'climate_zones': ['tropical', 'subtropical'],
                    'major_disasters': ['drought', 'flood', 'wildfire']
                },
                'Argentina': {
                    'code': 'AR',
                    'capital': 'Buenos Aires',
                    'coordinates': [-38.4161, -63.6167],
                    'climate_zones': ['temperate', 'subtropical'],
                    'major_disasters': ['flood', 'drought', 'heatwave']
                },
                'Chile': {
                    'code': 'CL',
                    'capital': 'Santiago',
                    'coordinates': [-35.6751, -71.5430],
                    'climate_zones': ['temperate', 'arid'],
                    'major_disasters': ['earthquake', 'wildfire', 'drought']
                }
            },
            'Oceania': {
                'Australia': {
                    'code': 'AU',
                    'capital': 'Canberra',
                    'coordinates': [-25.2744, 133.7751],
                    'climate_zones': ['tropical', 'subtropical', 'temperate', 'arid'],
                    'major_disasters': ['wildfire', 'drought', 'flood', 'cyclone']
                },
                'New Zealand': {
                    'code': 'NZ',
                    'capital': 'Wellington',
                    'coordinates': [-40.9006, 174.8860],
                    'climate_zones': ['temperate'],
                    'major_disasters': ['earthquake', 'flood', 'storm']
                }
            }
        }
    
    def _initialize_indian_states(self) -> Dict:
        """Initialize detailed Indian states and territories data"""
        return {
            'Andhra Pradesh': {
                'capital': 'Amaravati',
                'coordinates': [15.9129, 79.7400],
                'climate': 'tropical',
                'major_disasters': ['cyclone', 'drought', 'flood'],
                'population': 49386799
            },
            'Arunachal Pradesh': {
                'capital': 'Itanagar',
                'coordinates': [28.2180, 94.7278],
                'climate': 'subtropical',
                'major_disasters': ['flood', 'landslide', 'earthquake'],
                'population': 1382611
            },
            'Assam': {
                'capital': 'Dispur',
                'coordinates': [26.2006, 92.9376],
                'climate': 'subtropical',
                'major_disasters': ['flood', 'earthquake', 'landslide'],
                'population': 31169272
            },
            'Bihar': {
                'capital': 'Patna',
                'coordinates': [25.0961, 85.3131],
                'climate': 'subtropical',
                'major_disasters': ['flood', 'drought', 'heatwave'],
                'population': 103804637
            },
            'Chhattisgarh': {
                'capital': 'Raipur',
                'coordinates': [21.2787, 81.8661],
                'climate': 'tropical',
                'major_disasters': ['drought', 'flood', 'heatwave'],
                'population': 25540196
            },
            'Goa': {
                'capital': 'Panaji',
                'coordinates': [15.2993, 74.1240],
                'climate': 'tropical',
                'major_disasters': ['flood', 'cyclone'],
                'population': 1457723
            },
            'Gujarat': {
                'capital': 'Gandhinagar',
                'coordinates': [23.0225, 72.5714],
                'climate': 'arid',
                'major_disasters': ['drought', 'cyclone', 'earthquake'],
                'population': 60383628
            },
            'Haryana': {
                'capital': 'Chandigarh',
                'coordinates': [29.0588, 76.0856],
                'climate': 'subtropical',
                'major_disasters': ['drought', 'heatwave', 'flood'],
                'population': 25353081
            },
            'Himachal Pradesh': {
                'capital': 'Shimla',
                'coordinates': [31.1048, 77.1734],
                'climate': 'temperate',
                'major_disasters': ['landslide', 'flood', 'earthquake'],
                'population': 6864602
            },
            'Jharkhand': {
                'capital': 'Ranchi',
                'coordinates': [23.6102, 85.2799],
                'climate': 'subtropical',
                'major_disasters': ['drought', 'flood', 'heatwave'],
                'population': 32966238
            },
            'Karnataka': {
                'capital': 'Bengaluru',
                'coordinates': [15.3173, 75.7139],
                'climate': 'tropical',
                'major_disasters': ['drought', 'flood', 'cyclone'],
                'population': 61130704
            },
            'Kerala': {
                'capital': 'Thiruvananthapuram',
                'coordinates': [10.8505, 76.2711],
                'climate': 'tropical',
                'major_disasters': ['flood', 'landslide', 'drought'],
                'population': 33387677
            },
            'Madhya Pradesh': {
                'capital': 'Bhopal',
                'coordinates': [22.9734, 78.6569],
                'climate': 'subtropical',
                'major_disasters': ['drought', 'flood', 'heatwave'],
                'population': 72597565
            },
            'Maharashtra': {
                'capital': 'Mumbai',
                'coordinates': [19.7515, 75.7139],
                'climate': 'tropical',
                'major_disasters': ['drought', 'flood', 'cyclone'],
                'population': 112372972
            },
            'Manipur': {
                'capital': 'Imphal',
                'coordinates': [24.6637, 93.9063],
                'climate': 'subtropical',
                'major_disasters': ['flood', 'landslide', 'earthquake'],
                'population': 2855794
            },
            'Meghalaya': {
                'capital': 'Shillong',
                'coordinates': [25.4670, 91.3662],
                'climate': 'subtropical',
                'major_disasters': ['flood', 'landslide', 'earthquake'],
                'population': 2964007
            },
            'Mizoram': {
                'capital': 'Aizawl',
                'coordinates': [23.1645, 92.9376],
                'climate': 'subtropical',
                'major_disasters': ['landslide', 'flood', 'earthquake'],
                'population': 1091014
            },
            'Nagaland': {
                'capital': 'Kohima',
                'coordinates': [26.1584, 94.5624],
                'climate': 'subtropical',
                'major_disasters': ['landslide', 'flood', 'earthquake'],
                'population': 1980602
            },
            'Odisha': {
                'capital': 'Bhubaneswar',
                'coordinates': [20.9517, 85.0985],
                'climate': 'tropical',
                'major_disasters': ['cyclone', 'flood', 'drought'],
                'population': 42000000
            },
            'Punjab': {
                'capital': 'Chandigarh',
                'coordinates': [31.1471, 75.3412],
                'climate': 'subtropical',
                'major_disasters': ['drought', 'flood', 'heatwave'],
                'population': 27704236
            },
            'Rajasthan': {
                'capital': 'Jaipur',
                'coordinates': [27.0238, 74.2179],
                'climate': 'arid',
                'major_disasters': ['drought', 'heatwave', 'dust_storm'],
                'population': 68621012
            },
            'Sikkim': {
                'capital': 'Gangtok',
                'coordinates': [27.5330, 88.5122],
                'climate': 'temperate',
                'major_disasters': ['landslide', 'earthquake', 'flood'],
                'population': 607688
            },
            'Tamil Nadu': {
                'capital': 'Chennai',
                'coordinates': [11.1271, 78.6569],
                'climate': 'tropical',
                'major_disasters': ['cyclone', 'drought', 'flood'],
                'population': 72138958
            },
            'Telangana': {
                'capital': 'Hyderabad',
                'coordinates': [18.1124, 79.0193],
                'climate': 'tropical',
                'major_disasters': ['drought', 'flood', 'heatwave'],
                'population': 35003674
            },
            'Tripura': {
                'capital': 'Agartala',
                'coordinates': [23.9408, 91.9882],
                'climate': 'subtropical',
                'major_disasters': ['flood', 'landslide', 'cyclone'],
                'population': 3671032
            },
            'Uttar Pradesh': {
                'capital': 'Lucknow',
                'coordinates': [26.8467, 80.9462],
                'climate': 'subtropical',
                'major_disasters': ['flood', 'drought', 'heatwave'],
                'population': 199581477
            },
            'Uttarakhand': {
                'capital': 'Dehradun',
                'coordinates': [30.0668, 79.0193],
                'climate': 'temperate',
                'major_disasters': ['landslide', 'flood', 'earthquake'],
                'population': 10116752
            },
            'West Bengal': {
                'capital': 'Kolkata',
                'coordinates': [22.9868, 87.8550],
                'climate': 'tropical',
                'major_disasters': ['cyclone', 'flood', 'drought'],
                'population': 91347736
            }
        }
    
    def get_countries_by_continent(self, continent: str = None) -> Dict:
        """Get countries filtered by continent"""
        if continent:
            return self.countries_data.get(continent, {})
        return self.countries_data
    
    def get_country_info(self, continent: str, country: str) -> Dict:
        """Get detailed information about a specific country"""
        return self.countries_data.get(continent, {}).get(country, {})
    
    def get_indian_states(self) -> Dict:
        """Get all Indian states data"""
        return self.indian_states
    
    def get_state_info(self, state: str) -> Dict:
        """Get detailed information about a specific Indian state"""
        return self.indian_states.get(state, {})
    
    def fetch_weather_data(self, location: str, api_key: str = None) -> Dict:
        """Fetch real-time weather data from OpenWeatherMap API"""
        if not api_key:
            # Return sample data if no API key provided
            return self._generate_sample_weather_data(location)
        
        try:
            url = f"{self.api_endpoints['openweather']}weather"
            params = {
                'q': location,
                'appid': api_key,
                'units': 'metric'
            }
            
            response = requests.get(url, params=params)
            if response.status_code == 200:
                return response.json()
            else:
                st.warning(f"Weather API request failed: {response.status_code}")
                return self._generate_sample_weather_data(location)
                
        except Exception as e:
            st.error(f"Error fetching weather data: {str(e)}")
            return self._generate_sample_weather_data(location)
    
    def _generate_sample_weather_data(self, location: str) -> Dict:
        """Generate sample weather data for demonstration"""
        np.random.seed(hash(location) % 2**32)
        
        return {
            'name': location,
            'main': {
                'temp': round(np.random.normal(25, 10), 1),
                'humidity': int(np.random.uniform(40, 90)),
                'pressure': int(np.random.uniform(1000, 1020))
            },
            'weather': [{
                'main': np.random.choice(['Clear', 'Clouds', 'Rain', 'Thunderstorm']),
                'description': 'sample weather data'
            }],
            'wind': {
                'speed': round(np.random.uniform(2, 15), 1)
            },
            'visibility': int(np.random.uniform(5000, 10000))
        }
    
    def generate_climate_data(self, location: str, days: int = 365) -> pd.DataFrame:
        """Generate comprehensive climate data for a location"""
        np.random.seed(hash(location) % 2**32)
        
        dates = pd.date_range(start=datetime.now() - timedelta(days=days), 
                             end=datetime.now(), freq='D')
        
        # Base climate patterns based on location
        base_temp = 25 if 'tropical' in location.lower() else 15
        
        data = {
            'date': dates,
            'temperature': base_temp + 10 * np.sin(np.arange(len(dates)) * 2 * np.pi / 365) + np.random.normal(0, 3, len(dates)),
            'humidity': 60 + 20 * np.random.random(len(dates)),
            'precipitation': np.random.exponential(2, len(dates)),
            'wind_speed': 5 + 10 * np.random.random(len(dates)),
            'pressure': 1013 + 20 * np.random.normal(0, 1, len(dates)),
            'cloud_cover': 100 * np.random.random(len(dates)),
            'uv_index': np.clip(5 + 3 * np.random.random(len(dates)), 0, 11),
            'air_quality': np.random.uniform(50, 200, len(dates))
        }
        
        return pd.DataFrame(data)
    
    def get_disaster_statistics(self, location: str) -> Dict:
        """Get historical disaster statistics for a location"""
        # Sample disaster statistics
        disasters = ['flood', 'drought', 'cyclone', 'earthquake', 'wildfire', 'heatwave']
        
        stats = {}
        for disaster in disasters:
            frequency = np.random.poisson(2)  # Average 2 events per year
            severity = np.random.choice(['Low', 'Medium', 'High'], p=[0.5, 0.3, 0.2])
            last_occurrence = datetime.now() - timedelta(days=np.random.randint(30, 1095))
            
            stats[disaster] = {
                'annual_frequency': frequency,
                'average_severity': severity,
                'last_occurrence': last_occurrence.strftime('%Y-%m-%d'),
                'economic_impact': np.random.uniform(1, 100)  # Million USD
            }
        
        return stats
