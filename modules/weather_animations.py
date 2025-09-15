import streamlit as st
import requests
import json
from typing import Dict, List, Optional
from streamlit_lottie import st_lottie
import numpy as np

class WeatherAnimations:
    """Dynamic weather-based animations and backgrounds"""
    
    def __init__(self):
        self.weather_animation_mapping = {
            'clear': 'sun',
            'sunny': 'sun', 
            'clouds': 'clouds',
            'cloudy': 'clouds',
            'rain': 'rain',
            'drizzle': 'rain',
            'thunderstorm': 'lightning',
            'storm': 'lightning',
            'snow': 'snow',
            'mist': 'clouds',
            'fog': 'clouds',
            'haze': 'clouds'
        }
        
        self.lottie_animations = {
            'sun': 'https://assets4.lottiefiles.com/packages/lf20_UJNc2t.json',
            'rain': 'https://assets5.lottiefiles.com/packages/lf20_puciaact.json',
            'clouds': 'https://assets10.lottiefiles.com/packages/lf20_V9t630.json',
            'lightning': 'https://assets4.lottiefiles.com/packages/lf20_t9gkkhz4.json',
            'snow': 'https://assets9.lottiefiles.com/packages/lf20_zy4dxobp.json'
        }
        
        self.emoji_animations = {
            'sun': ['☀️', '🌞', '🌅', '🌤️'],
            'rain': ['🌧️', '☔', '💧', '🌦️'],
            'clouds': ['☁️', '⛅', '🌤️', '⛈️'],
            'lightning': ['⚡', '🌩️', '⛈️', '🌪️'],
            'snow': ['❄️', '🌨️', '⛄', '🏔️'],
            'earth': ['🌍', '🌎', '🌏', '🌐']
        }
    
    def get_weather_condition(self, weather_data: Dict) -> str:
        """Extract weather condition from API response"""
        try:
            if 'weather' in weather_data and len(weather_data['weather']) > 0:
                condition = weather_data['weather'][0]['main'].lower()
                return self.weather_animation_mapping.get(condition, 'clouds')
            return 'clouds'
        except:
            return 'clouds'
    
    def load_lottie_animation(self, url: str) -> Optional[Dict]:
        """Load Lottie animation from URL with error handling"""
        try:
            response = requests.get(url, timeout=5)
            if response.status_code == 200:
                return response.json()
        except:
            pass
        return None
    
    def display_weather_animation(self, weather_condition: str, height: int = 200, key: str = None):
        """Display weather-appropriate animation"""
        
        # Try Lottie animation first
        if weather_condition in self.lottie_animations:
            animation_url = self.lottie_animations[weather_condition]
            animation_data = self.load_lottie_animation(animation_url)
            
            if animation_data:
                try:
                    st_lottie(animation_data, height=height, key=key)
                    return
                except:
                    pass
        
        # Fallback to emoji animation
        self.display_emoji_animation(weather_condition, key=key)
    
    def display_emoji_animation(self, animation_type: str, key: str = None):
        """Display animated emoji sequence"""
        
        if animation_type in self.emoji_animations:
            emojis = self.emoji_animations[animation_type]
            
            # Create animated emoji display
            st.markdown(f"""
            <div class="weather-animation" style="
                text-align: center; 
                font-size: 4rem; 
                animation: weatherPulse 3s ease-in-out infinite;
                margin: 1rem 0;
            ">
                <span class="emoji-rotate">{emojis[0]}</span>
                <span class="emoji-float">{emojis[1] if len(emojis) > 1 else emojis[0]}</span>
                <span class="emoji-bounce">{emojis[2] if len(emojis) > 2 else emojis[0]}</span>
            </div>
            
            <style>
            @keyframes weatherPulse {{
                0%, 100% {{ transform: scale(1); opacity: 0.8; }}
                50% {{ transform: scale(1.1); opacity: 1; }}
            }}
            
            @keyframes emojiFloat {{
                0%, 100% {{ transform: translateY(0px); }}
                50% {{ transform: translateY(-10px); }}
            }}
            
            @keyframes emojiBounce {{
                0%, 100% {{ transform: translateY(0px); }}
                25% {{ transform: translateY(-5px); }}
                75% {{ transform: translateY(-2px); }}
            }}
            
            .emoji-float {{
                animation: emojiFloat 2s ease-in-out infinite;
                display: inline-block;
                margin: 0 0.2rem;
            }}
            
            .emoji-bounce {{
                animation: emojiBounce 1.5s ease-in-out infinite;
                display: inline-block;
                margin: 0 0.2rem;
            }}
            
            .emoji-rotate {{
                animation: weatherPulse 2.5s ease-in-out infinite;
                display: inline-block;
                margin: 0 0.2rem;
            }}
            </style>
            """, unsafe_allow_html=True)
        else:
            # Default animation
            st.markdown("""
            <div style="text-align: center; font-size: 3rem; animation: pulse 2s infinite;">
                🌤️
            </div>
            """, unsafe_allow_html=True)
    
    def get_dynamic_background_css(self, weather_condition: str, temperature: float = 20) -> str:
        """Generate dynamic CSS background based on weather"""
        
        # Temperature-based color adjustments
        if temperature > 30:
            temp_color = "rgba(255, 100, 100, 0.3)"  # Hot - Red tint
        elif temperature > 20:
            temp_color = "rgba(255, 200, 100, 0.3)"  # Warm - Orange tint
        elif temperature > 10:
            temp_color = "rgba(100, 200, 255, 0.3)"  # Cool - Blue tint
        else:
            temp_color = "rgba(150, 150, 255, 0.4)"  # Cold - Purple tint
        
        # Weather-specific backgrounds
        weather_backgrounds = {
            'sun': f"""
                background: linear-gradient(135deg, #FFD700 0%, #FFA500 50%, #FF6347 100%);
                background-image: 
                    radial-gradient(circle at 25% 25%, {temp_color} 0%, transparent 50%),
                    radial-gradient(circle at 75% 75%, rgba(255, 215, 0, 0.4) 0%, transparent 50%);
            """,
            'rain': f"""
                background: linear-gradient(135deg, #4682B4 0%, #2F4F4F 50%, #191970 100%);
                background-image: 
                    radial-gradient(circle at 30% 20%, {temp_color} 0%, transparent 50%),
                    radial-gradient(circle at 70% 80%, rgba(70, 130, 180, 0.4) 0%, transparent 50%);
            """,
            'clouds': f"""
                background: linear-gradient(135deg, #87CEEB 0%, #708090 50%, #2F4F4F 100%);
                background-image: 
                    radial-gradient(circle at 40% 30%, {temp_color} 0%, transparent 50%),
                    radial-gradient(circle at 60% 70%, rgba(135, 206, 235, 0.4) 0%, transparent 50%);
            """,
            'lightning': f"""
                background: linear-gradient(135deg, #2F2F2F 0%, #4B0082 50%, #000000 100%);
                background-image: 
                    radial-gradient(circle at 20% 80%, {temp_color} 0%, transparent 50%),
                    radial-gradient(circle at 80% 20%, rgba(255, 255, 0, 0.3) 0%, transparent 50%);
            """,
            'snow': f"""
                background: linear-gradient(135deg, #F0F8FF 0%, #E6E6FA 50%, #D3D3D3 100%);
                background-image: 
                    radial-gradient(circle at 35% 35%, {temp_color} 0%, transparent 50%),
                    radial-gradient(circle at 65% 65%, rgba(240, 248, 255, 0.6) 0%, transparent 50%);
            """
        }
        
        return weather_backgrounds.get(weather_condition, weather_backgrounds['clouds'])
    
    def apply_weather_background(self, weather_condition: str, temperature: float = 20):
        """Apply weather-appropriate background to the app"""
        
        background_css = self.get_dynamic_background_css(weather_condition, temperature)
        
        st.markdown(f"""
        <style>
        .stApp {{
            {background_css}
            background-attachment: fixed;
            transition: background 1s ease-in-out;
        }}
        
        /* Weather-specific particle effects */
        .weather-particles {{
            position: fixed;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            pointer-events: none;
            z-index: -1;
        }}
        
        /* Rain effect */
        .rain-particle {{
            position: absolute;
            background: linear-gradient(transparent, rgba(255,255,255,0.6), transparent);
            width: 2px;
            height: 20px;
            animation: rainFall 1s linear infinite;
        }}
        
        @keyframes rainFall {{
            0% {{ transform: translateY(-100vh); }}
            100% {{ transform: translateY(100vh); }}
        }}
        
        /* Snow effect */
        .snow-particle {{
            position: absolute;
            background: white;
            border-radius: 50%;
            width: 4px;
            height: 4px;
            animation: snowFall 3s linear infinite;
        }}
        
        @keyframes snowFall {{
            0% {{ transform: translateY(-100vh) rotate(0deg); }}
            100% {{ transform: translateY(100vh) rotate(360deg); }}
        }}
        
        /* Enhanced glass morphism for weather */
        .main-header, .metric-card, .country-selector, .projection-card {{
            backdrop-filter: blur(15px) saturate(180%);
            background: rgba(255, 255, 255, 0.1);
            border: 1px solid rgba(255, 255, 255, 0.2);
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
        }}
        </style>
        """, unsafe_allow_html=True)
    
    def create_weather_particles(self, weather_condition: str, particle_count: int = 50):
        """Create animated weather particles"""
        
        if weather_condition == 'rain':
            particles_html = ""
            for i in range(particle_count):
                left = np.random.randint(0, 100)
                delay = np.random.uniform(0, 2)
                particles_html += f"""
                <div class="rain-particle" style="
                    left: {left}%; 
                    animation-delay: {delay}s;
                    animation-duration: {np.random.uniform(0.5, 1.5)}s;
                "></div>
                """
            
            st.markdown(f"""
            <div class="weather-particles">
                {particles_html}
            </div>
            """, unsafe_allow_html=True)
        
        elif weather_condition == 'snow':
            particles_html = ""
            for i in range(particle_count // 2):  # Fewer snow particles
                left = np.random.randint(0, 100)
                delay = np.random.uniform(0, 3)
                particles_html += f"""
                <div class="snow-particle" style="
                    left: {left}%; 
                    animation-delay: {delay}s;
                    animation-duration: {np.random.uniform(2, 4)}s;
                "></div>
                """
            
            st.markdown(f"""
            <div class="weather-particles">
                {particles_html}
            </div>
            """, unsafe_allow_html=True)
    
    def get_weather_insights(self, weather_data: Dict) -> Dict:
        """Generate weather-based insights and recommendations"""
        
        try:
            temp = weather_data['main']['temp']
            humidity = weather_data['main']['humidity']
            condition = weather_data['weather'][0]['main'].lower()
            
            insights = {
                'comfort_level': 'Comfortable',
                'risk_factors': [],
                'recommendations': [],
                'disaster_alerts': []
            }
            
            # Temperature analysis
            if temp > 35:
                insights['comfort_level'] = 'Very Hot'
                insights['risk_factors'].append('Heat stress risk')
                insights['recommendations'].append('Stay hydrated and avoid outdoor activities')
                if temp > 40:
                    insights['disaster_alerts'].append('Extreme heat warning')
            elif temp < 5:
                insights['comfort_level'] = 'Very Cold'
                insights['risk_factors'].append('Hypothermia risk')
                insights['recommendations'].append('Wear warm clothing and limit exposure')
                if temp < -5:
                    insights['disaster_alerts'].append('Extreme cold warning')
            
            # Humidity analysis
            if humidity > 80:
                insights['risk_factors'].append('High humidity discomfort')
                insights['recommendations'].append('Use air conditioning or dehumidifier')
            elif humidity < 30:
                insights['risk_factors'].append('Low humidity - dry conditions')
                insights['recommendations'].append('Use humidifier and stay hydrated')
            
            # Weather condition analysis
            if condition in ['thunderstorm', 'storm']:
                insights['disaster_alerts'].append('Severe weather alert')
                insights['recommendations'].append('Stay indoors and avoid travel')
            elif condition == 'rain':
                insights['recommendations'].append('Carry umbrella and drive carefully')
            elif condition == 'snow':
                insights['recommendations'].append('Exercise caution while driving')
                insights['risk_factors'].append('Slippery road conditions')
            
            return insights
            
        except Exception as e:
            return {
                'comfort_level': 'Unknown',
                'risk_factors': [],
                'recommendations': ['Weather data unavailable'],
                'disaster_alerts': []
            }
