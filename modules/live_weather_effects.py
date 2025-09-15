import streamlit as st
import random
import time
from typing import Dict, List, Optional
import numpy as np

class LiveWeatherEffects:
    """Advanced live weather effects with rain, snow, and cloudy animations"""
    
    def __init__(self):
        self.weather_conditions = {
            'rain': {'emoji': '🌧️', 'particles': 'rain', 'intensity': 100},
            'drizzle': {'emoji': '🌦️', 'particles': 'drizzle', 'intensity': 50},
            'snow': {'emoji': '❄️', 'particles': 'snow', 'intensity': 80},
            'cloudy': {'emoji': '☁️', 'particles': 'clouds', 'intensity': 5},
            'storm': {'emoji': '⛈️', 'particles': 'storm', 'intensity': 150},
            'sunny': {'emoji': '☀️', 'particles': 'none', 'intensity': 0},
            'clear': {'emoji': '🌤️', 'particles': 'none', 'intensity': 0}
        }
    
    def create_live_rain_effect(self, intensity: int = 100) -> str:
        """Create realistic rain animation with varying intensities"""
        
        rain_css = f"""
        <style>
        .rain-container {{
            position: fixed;
            top: 0;
            left: 0;
            width: 100vw;
            height: 100vh;
            pointer-events: none;
            z-index: 1000;
            overflow: hidden;
        }}
        
        .raindrop {{
            position: absolute;
            background: linear-gradient(to bottom, 
                rgba(174, 194, 224, 0.8) 0%, 
                rgba(174, 194, 224, 0.4) 50%, 
                transparent 100%);
            width: 2px;
            border-radius: 0 0 50% 50%;
            animation: rain-fall linear infinite;
        }}
        
        .raindrop.heavy {{
            width: 3px;
            height: 25px;
            background: linear-gradient(to bottom, 
                rgba(135, 206, 235, 0.9) 0%, 
                rgba(135, 206, 235, 0.5) 50%, 
                transparent 100%);
        }}
        
        .raindrop.light {{
            width: 1px;
            height: 12px;
            background: linear-gradient(to bottom, 
                rgba(174, 194, 224, 0.6) 0%, 
                rgba(174, 194, 224, 0.3) 50%, 
                transparent 100%);
        }}
        
        @keyframes rain-fall {{
            0% {{
                transform: translateY(-100vh) translateX(0px);
                opacity: 1;
            }}
            100% {{
                transform: translateY(100vh) translateX(-50px);
                opacity: 0;
            }}
        }}
        
        .rain-splash {{
            position: absolute;
            bottom: 0;
            width: 100%;
            height: 20px;
            background: linear-gradient(to top, 
                rgba(174, 194, 224, 0.3) 0%, 
                transparent 100%);
            animation: splash-effect 2s ease-in-out infinite;
        }}
        
        @keyframes splash-effect {{
            0%, 100% {{ opacity: 0.3; }}
            50% {{ opacity: 0.6; }}
        }}
        </style>
        
        <div class="rain-container" id="rain-container">
            <div class="rain-splash"></div>
        </div>
        
        <script>
        function createRaindrops() {{
            const container = document.getElementById('rain-container');
            if (!container) return;
            
            // Clear existing raindrops
            const existingDrops = container.querySelectorAll('.raindrop');
            existingDrops.forEach(drop => drop.remove());
            
            const intensity = {intensity};
            
            for (let i = 0; i < intensity; i++) {{
                const drop = document.createElement('div');
                
                // Random drop type
                const dropType = Math.random();
                if (dropType < 0.3) {{
                    drop.className = 'raindrop heavy';
                    drop.style.height = Math.random() * 10 + 20 + 'px';
                }} else if (dropType < 0.7) {{
                    drop.className = 'raindrop';
                    drop.style.height = Math.random() * 8 + 15 + 'px';
                }} else {{
                    drop.className = 'raindrop light';
                    drop.style.height = Math.random() * 6 + 10 + 'px';
                }}
                
                // Random position and timing
                drop.style.left = Math.random() * 100 + '%';
                drop.style.animationDuration = (Math.random() * 0.5 + 0.3) + 's';
                drop.style.animationDelay = Math.random() * 2 + 's';
                
                container.appendChild(drop);
            }}
        }}
        
        // Create initial raindrops
        createRaindrops();
        
        // Refresh raindrops every 3 seconds
        setInterval(createRaindrops, 3000);
        </script>
        """
        
        return rain_css
    
    def create_live_snow_effect(self, intensity: int = 80) -> str:
        """Create realistic snow animation with different snowflake types"""
        
        snow_css = f"""
        <style>
        .snow-container {{
            position: fixed;
            top: 0;
            left: 0;
            width: 100vw;
            height: 100vh;
            pointer-events: none;
            z-index: 1000;
            overflow: hidden;
        }}
        
        .snowflake {{
            position: absolute;
            color: white;
            font-size: 1em;
            animation: snow-fall linear infinite;
            text-shadow: 1px 1px 2px rgba(0,0,0,0.3);
        }}
        
        .snowflake.large {{
            font-size: 1.5em;
            animation-duration: 8s;
        }}
        
        .snowflake.medium {{
            font-size: 1.2em;
            animation-duration: 6s;
        }}
        
        .snowflake.small {{
            font-size: 0.8em;
            animation-duration: 4s;
        }}
        
        @keyframes snow-fall {{
            0% {{
                transform: translateY(-100vh) rotate(0deg);
                opacity: 1;
            }}
            100% {{
                transform: translateY(100vh) rotate(360deg);
                opacity: 0;
            }}
        }}
        
        .snow-ground {{
            position: absolute;
            bottom: 0;
            width: 100%;
            height: 30px;
            background: linear-gradient(to top, 
                rgba(255, 255, 255, 0.4) 0%, 
                rgba(255, 255, 255, 0.1) 50%,
                transparent 100%);
            animation: snow-accumulate 10s ease-in-out infinite;
        }}
        
        @keyframes snow-accumulate {{
            0%, 100% {{ height: 20px; opacity: 0.3; }}
            50% {{ height: 35px; opacity: 0.5; }}
        }}
        </style>
        
        <div class="snow-container" id="snow-container">
            <div class="snow-ground"></div>
        </div>
        
        <script>
        function createSnowflakes() {{
            const container = document.getElementById('snow-container');
            if (!container) return;
            
            // Clear existing snowflakes
            const existingFlakes = container.querySelectorAll('.snowflake');
            existingFlakes.forEach(flake => flake.remove());
            
            const intensity = {intensity};
            const snowflakeTypes = ['❄', '❅', '❆', '✻', '✼', '❋', '❊'];
            
            for (let i = 0; i < intensity; i++) {{
                const flake = document.createElement('div');
                
                // Random snowflake type and size
                const sizeType = Math.random();
                if (sizeType < 0.2) {{
                    flake.className = 'snowflake large';
                }} else if (sizeType < 0.6) {{
                    flake.className = 'snowflake medium';
                }} else {{
                    flake.className = 'snowflake small';
                }}
                
                // Random snowflake character
                flake.innerHTML = snowflakeTypes[Math.floor(Math.random() * snowflakeTypes.length)];
                
                // Random position and timing
                flake.style.left = Math.random() * 100 + '%';
                flake.style.animationDelay = Math.random() * 8 + 's';
                flake.style.animationDuration = (Math.random() * 4 + 4) + 's';
                
                container.appendChild(flake);
            }}
        }}
        
        // Create initial snowflakes
        createSnowflakes();
        
        // Refresh snowflakes every 8 seconds
        setInterval(createSnowflakes, 8000);
        </script>
        """
        
        return snow_css
    
    def create_live_cloud_effect(self, intensity: int = 5) -> str:
        """Create animated cloudy background with moving clouds"""
        
        cloud_css = f"""
        <style>
        .cloud-container {{
            position: fixed;
            top: 0;
            left: 0;
            width: 100vw;
            height: 100vh;
            pointer-events: none;
            z-index: -1;
            overflow: hidden;
        }}
        
        .cloud {{
            position: absolute;
            background: rgba(255, 255, 255, 0.6);
            border-radius: 100px;
            opacity: 0.8;
            animation: cloud-drift linear infinite;
        }}
        
        .cloud::before,
        .cloud::after {{
            content: '';
            position: absolute;
            background: rgba(255, 255, 255, 0.6);
            border-radius: 100px;
        }}
        
        .cloud.large {{
            width: 120px;
            height: 60px;
            animation-duration: 40s;
        }}
        
        .cloud.large::before {{
            width: 60px;
            height: 60px;
            top: -30px;
            left: 20px;
        }}
        
        .cloud.large::after {{
            width: 80px;
            height: 80px;
            top: -40px;
            right: 20px;
        }}
        
        .cloud.medium {{
            width: 80px;
            height: 40px;
            animation-duration: 30s;
        }}
        
        .cloud.medium::before {{
            width: 40px;
            height: 40px;
            top: -20px;
            left: 15px;
        }}
        
        .cloud.medium::after {{
            width: 50px;
            height: 50px;
            top: -25px;
            right: 15px;
        }}
        
        .cloud.small {{
            width: 60px;
            height: 30px;
            animation-duration: 25s;
        }}
        
        .cloud.small::before {{
            width: 30px;
            height: 30px;
            top: -15px;
            left: 10px;
        }}
        
        .cloud.small::after {{
            width: 35px;
            height: 35px;
            top: -18px;
            right: 10px;
        }}
        
        @keyframes cloud-drift {{
            0% {{
                transform: translateX(-200px);
                opacity: 0;
            }}
            10% {{
                opacity: 0.8;
            }}
            90% {{
                opacity: 0.8;
            }}
            100% {{
                transform: translateX(calc(100vw + 200px));
                opacity: 0;
            }}
        }}
        
        .cloud-shadow {{
            position: absolute;
            width: 100%;
            height: 100%;
            background: linear-gradient(135deg, 
                rgba(108, 117, 125, 0.1) 0%, 
                rgba(108, 117, 125, 0.05) 100%);
            animation: shadow-shift 15s ease-in-out infinite;
        }}
        
        @keyframes shadow-shift {{
            0%, 100% {{ opacity: 0.1; }}
            50% {{ opacity: 0.3; }}
        }}
        </style>
        
        <div class="cloud-container" id="cloud-container">
            <div class="cloud-shadow"></div>
        </div>
        
        <script>
        function createClouds() {{
            const container = document.getElementById('cloud-container');
            if (!container) return;
            
            // Clear existing clouds
            const existingClouds = container.querySelectorAll('.cloud');
            existingClouds.forEach(cloud => cloud.remove());
            
            const intensity = {intensity};
            
            for (let i = 0; i < intensity; i++) {{
                const cloud = document.createElement('div');
                
                // Random cloud size
                const sizeType = Math.random();
                if (sizeType < 0.3) {{
                    cloud.className = 'cloud large';
                }} else if (sizeType < 0.7) {{
                    cloud.className = 'cloud medium';
                }} else {{
                    cloud.className = 'cloud small';
                }}
                
                // Random vertical position
                cloud.style.top = Math.random() * 40 + '%';
                
                // Random animation delay and duration variation
                cloud.style.animationDelay = Math.random() * 20 + 's';
                const baseDuration = parseFloat(getComputedStyle(cloud).animationDuration);
                cloud.style.animationDuration = (baseDuration + Math.random() * 10) + 's';
                
                container.appendChild(cloud);
            }}
        }}
        
        // Create initial clouds
        createClouds();
        
        // Add new clouds periodically
        setInterval(() => {{
            const container = document.getElementById('cloud-container');
            if (container && container.children.length < {intensity + 2}) {{
                createClouds();
            }}
        }}, 15000);
        </script>
        """
        
        return cloud_css
    
    def create_storm_effect(self, intensity: int = 150) -> str:
        """Create dramatic storm effect with lightning and heavy rain"""
        
        storm_css = f"""
        <style>
        .storm-container {{
            position: fixed;
            top: 0;
            left: 0;
            width: 100vw;
            height: 100vh;
            pointer-events: none;
            z-index: 1000;
            overflow: hidden;
        }}
        
        .lightning-flash {{
            position: absolute;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            background: rgba(255, 255, 255, 0.9);
            opacity: 0;
            animation: lightning 8s ease-in-out infinite;
        }}
        
        @keyframes lightning {{
            0%, 90%, 100% {{ opacity: 0; }}
            92%, 94% {{ opacity: 0.8; }}
            93% {{ opacity: 0; }}
        }}
        
        .storm-rain {{
            position: absolute;
            background: linear-gradient(to bottom, 
                rgba(135, 206, 235, 0.9) 0%, 
                rgba(135, 206, 235, 0.6) 50%, 
                transparent 100%);
            width: 3px;
            border-radius: 0 0 50% 50%;
            animation: storm-fall linear infinite;
        }}
        
        @keyframes storm-fall {{
            0% {{
                transform: translateY(-100vh) translateX(0px);
                opacity: 1;
            }}
            100% {{
                transform: translateY(100vh) translateX(-80px);
                opacity: 0;
            }}
        }}
        
        .storm-clouds {{
            position: absolute;
            top: 0;
            left: 0;
            width: 100%;
            height: 40%;
            background: linear-gradient(to bottom,
                rgba(47, 79, 79, 0.8) 0%,
                rgba(47, 79, 79, 0.4) 50%,
                transparent 100%);
            animation: storm-clouds-move 12s ease-in-out infinite;
        }}
        
        @keyframes storm-clouds-move {{
            0%, 100% {{ transform: translateX(0px); }}
            50% {{ transform: translateX(20px); }}
        }}
        </style>
        
        <div class="storm-container" id="storm-container">
            <div class="storm-clouds"></div>
            <div class="lightning-flash"></div>
        </div>
        
        <script>
        function createStormRain() {{
            const container = document.getElementById('storm-container');
            if (!container) return;
            
            // Clear existing rain
            const existingRain = container.querySelectorAll('.storm-rain');
            existingRain.forEach(drop => drop.remove());
            
            const intensity = {intensity};
            
            for (let i = 0; i < intensity; i++) {{
                const drop = document.createElement('div');
                drop.className = 'storm-rain';
                
                // Heavy rain properties
                drop.style.height = Math.random() * 15 + 25 + 'px';
                drop.style.left = Math.random() * 100 + '%';
                drop.style.animationDuration = (Math.random() * 0.3 + 0.2) + 's';
                drop.style.animationDelay = Math.random() * 1 + 's';
                
                container.appendChild(drop);
            }}
        }}
        
        // Create initial storm rain
        createStormRain();
        
        // Refresh storm rain every 2 seconds
        setInterval(createStormRain, 2000);
        </script>
        """
        
        return storm_css
    
    def apply_weather_theme(self, weather_condition: str, location: str = "Global") -> Dict:
        """Apply comprehensive live weather theme"""
        
        # Get weather configuration
        config = self.weather_conditions.get(weather_condition.lower(), self.weather_conditions['cloudy'])
        
        # Apply appropriate background gradient
        background_gradients = {
            'rain': 'linear-gradient(135deg, #2c3e50 0%, #34495e 50%, #2c3e50 100%)',
            'drizzle': 'linear-gradient(135deg, #34495e 0%, #2c3e50 50%, #34495e 100%)',
            'snow': 'linear-gradient(135deg, #ecf0f1 0%, #bdc3c7 50%, #95a5a6 100%)',
            'cloudy': 'linear-gradient(135deg, #95a5a6 0%, #7f8c8d 50%, #95a5a6 100%)',
            'storm': 'linear-gradient(135deg, #2c3e50 0%, #34495e 30%, #2c3e50 100%)',
            'sunny': 'linear-gradient(135deg, #f39c12 0%, #e74c3c 50%, #f39c12 100%)',
            'clear': 'linear-gradient(135deg, #3498db 0%, #2980b9 50%, #3498db 100%)'
        }
        
        # Apply base background
        background = background_gradients.get(weather_condition.lower(), background_gradients['cloudy'])
        
        st.markdown(f"""
        <style>
        .stApp {{
            background: {background};
            background-attachment: fixed;
            transition: background 2s ease-in-out;
        }}
        
        /* Enhanced glass morphism for weather effects */
        .main > div, .block-container, [data-testid="stSidebar"] > div {{
            backdrop-filter: blur(10px) saturate(180%);
            background: rgba(255, 255, 255, 0.1);
            border-radius: 15px;
            border: 1px solid rgba(255, 255, 255, 0.2);
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
        }}
        
        /* Weather widget styling */
        .weather-widget {{
            backdrop-filter: blur(15px) saturate(200%);
            background: rgba(255, 255, 255, 0.15);
            border: 1px solid rgba(255, 255, 255, 0.3);
            box-shadow: 0 12px 40px rgba(0, 0, 0, 0.4);
        }}
        </style>
        """, unsafe_allow_html=True)
        
        # Apply weather-specific effects
        if config['particles'] == 'rain':
            effect_html = self.create_live_rain_effect(config['intensity'])
            st.markdown(effect_html, unsafe_allow_html=True)
        elif config['particles'] == 'drizzle':
            effect_html = self.create_live_rain_effect(config['intensity'] // 2)
            st.markdown(effect_html, unsafe_allow_html=True)
        elif config['particles'] == 'snow':
            effect_html = self.create_live_snow_effect(config['intensity'])
            st.markdown(effect_html, unsafe_allow_html=True)
        elif config['particles'] == 'clouds':
            effect_html = self.create_live_cloud_effect(config['intensity'])
            st.markdown(effect_html, unsafe_allow_html=True)
        elif config['particles'] == 'storm':
            effect_html = self.create_storm_effect(config['intensity'])
            st.markdown(effect_html, unsafe_allow_html=True)
        
        # Display weather widget
        self.display_weather_widget(weather_condition, location, config['emoji'])
        
        return {
            'condition': weather_condition,
            'location': location,
            'effects_applied': True,
            'particle_type': config['particles'],
            'intensity': config['intensity']
        }
    
    def display_weather_widget(self, condition: str, location: str, emoji: str):
        """Display animated weather information widget"""
        
        st.markdown(f"""
        <div class="weather-widget" style="
            position: fixed;
            top: 20px;
            right: 20px;
            padding: 20px;
            border-radius: 25px;
            z-index: 1001;
            min-width: 150px;
            text-align: center;
            animation: weather-pulse 4s ease-in-out infinite;
        ">
            <div style="font-size: 32px; margin-bottom: 10px; animation: weather-bounce 2s ease-in-out infinite;">
                {emoji}
            </div>
            <div style="font-size: 16px; font-weight: 600; color: #2c3e50; margin-bottom: 5px;">
                {condition.title()}
            </div>
            <div style="font-size: 12px; color: #7f8c8d; margin-bottom: 8px;">
                📍 {location}
            </div>
            <div style="font-size: 10px; color: #95a5a6;">
                🔴 LIVE
            </div>
        </div>
        
        <style>
        @keyframes weather-pulse {{
            0%, 100% {{ 
                transform: scale(1); 
                box-shadow: 0 12px 40px rgba(0, 0, 0, 0.4); 
            }}
            50% {{ 
                transform: scale(1.02); 
                box-shadow: 0 16px 50px rgba(0, 0, 0, 0.5); 
            }}
        }}
        
        @keyframes weather-bounce {{
            0%, 100% {{ transform: translateY(0px); }}
            50% {{ transform: translateY(-8px); }}
        }}
        </style>
        """, unsafe_allow_html=True)
    
    def get_random_weather(self) -> str:
        """Get random weather condition for demo purposes"""
        conditions = ['rain', 'snow', 'cloudy', 'storm', 'sunny', 'drizzle']
        return random.choice(conditions)
