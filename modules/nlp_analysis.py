import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import streamlit as st
import re
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# NLP imports with fallbacks
try:
    import nltk
    from nltk.sentiment import SentimentIntensityAnalyzer
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize, sent_tokenize
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False

try:
    from textblob import TextBlob
    TEXTBLOB_AVAILABLE = True
except ImportError:
    TEXTBLOB_AVAILABLE = False

class NLPAnalysis:
    """Natural Language Processing for social media and news analysis"""
    
    def __init__(self):
        self.sentiment_analyzer = None
        self.stop_words = set()
        self.disaster_keywords = self._initialize_disaster_keywords()
        self.initialize_nlp_tools()
        
    def initialize_nlp_tools(self):
        """Initialize NLP tools with fallback handling"""
        global NLTK_AVAILABLE
        if NLTK_AVAILABLE:
            try:
                # Download required NLTK data
                nltk.download('vader_lexicon', quiet=True)
                nltk.download('punkt', quiet=True)
                nltk.download('stopwords', quiet=True)
                
                self.sentiment_analyzer = SentimentIntensityAnalyzer()
                self.stop_words = set(stopwords.words('english'))
            except Exception as e:
                st.warning(f"NLTK initialization failed: {str(e)}. Using fallback methods.")
                NLTK_AVAILABLE = False
    
    def _initialize_disaster_keywords(self) -> Dict[str, List[str]]:
        """Initialize disaster-related keywords for classification"""
        return {
            'flood': [
                'flood', 'flooding', 'inundation', 'overflow', 'deluge', 'torrent',
                'waterlogged', 'submerged', 'drowning', 'evacuation', 'rescue',
                'dam burst', 'river overflow', 'heavy rain', 'monsoon'
            ],
            'drought': [
                'drought', 'dry', 'arid', 'water shortage', 'water crisis',
                'parched', 'dehydration', 'crop failure', 'famine', 'barren',
                'rainless', 'water scarcity', 'reservoir empty'
            ],
            'wildfire': [
                'wildfire', 'forest fire', 'bushfire', 'blaze', 'inferno',
                'smoke', 'burning', 'flames', 'fire outbreak', 'combustion',
                'arson', 'fire spread', 'evacuation zone'
            ],
            'earthquake': [
                'earthquake', 'quake', 'tremor', 'seismic', 'aftershock',
                'magnitude', 'epicenter', 'fault line', 'tectonic', 'richter',
                'building collapse', 'structural damage'
            ],
            'cyclone': [
                'cyclone', 'hurricane', 'typhoon', 'storm', 'tornado',
                'wind speed', 'eye of storm', 'landfall', 'storm surge',
                'tropical depression', 'weather warning', 'high winds'
            ],
            'heatwave': [
                'heatwave', 'extreme heat', 'heat stroke', 'temperature soaring',
                'scorching', 'sweltering', 'heat advisory', 'heat index',
                'thermal stress', 'heat exhaustion'
            ]
        }
    
    def analyze_text_sentiment(self, text: str) -> Dict:
        """Analyze sentiment of text using available NLP tools"""
        
        if not text or len(text.strip()) == 0:
            return {'compound': 0.0, 'positive': 0.0, 'negative': 0.0, 'neutral': 1.0}
        
        # Try NLTK VADER first
        global NLTK_AVAILABLE
        if NLTK_AVAILABLE and self.sentiment_analyzer:
            try:
                scores = self.sentiment_analyzer.polarity_scores(text)
                return scores
            except Exception:
                pass
        
        # Try TextBlob as fallback
        global TEXTBLOB_AVAILABLE
        if TEXTBLOB_AVAILABLE:
            try:
                blob = TextBlob(text)
                polarity = blob.sentiment.polarity
                
                # Convert TextBlob polarity to VADER-like format
                if polarity > 0.1:
                    return {'compound': polarity, 'positive': polarity, 'negative': 0.0, 'neutral': 1-polarity}
                elif polarity < -0.1:
                    return {'compound': polarity, 'positive': 0.0, 'negative': abs(polarity), 'neutral': 1-abs(polarity)}
                else:
                    return {'compound': 0.0, 'positive': 0.0, 'negative': 0.0, 'neutral': 1.0}
            except Exception:
                pass
        
        # Simple rule-based fallback
        return self._simple_sentiment_analysis(text)
    
    def _simple_sentiment_analysis(self, text: str) -> Dict:
        """Simple rule-based sentiment analysis fallback"""
        
        positive_words = ['good', 'great', 'excellent', 'amazing', 'wonderful', 'fantastic', 'awesome', 'perfect', 'love', 'happy']
        negative_words = ['bad', 'terrible', 'awful', 'horrible', 'disaster', 'crisis', 'emergency', 'danger', 'threat', 'fear', 'panic', 'death', 'destroy']
        
        text_lower = text.lower()
        
        pos_count = sum(1 for word in positive_words if word in text_lower)
        neg_count = sum(1 for word in negative_words if word in text_lower)
        
        total_words = len(text.split())
        
        if total_words == 0:
            return {'compound': 0.0, 'positive': 0.0, 'negative': 0.0, 'neutral': 1.0}
        
        pos_score = pos_count / total_words
        neg_score = neg_count / total_words
        
        compound = pos_score - neg_score
        neutral = max(0, 1 - pos_score - neg_score)
        
        return {
            'compound': compound,
            'positive': pos_score,
            'negative': neg_score,
            'neutral': neutral
        }
    
    def classify_disaster_type(self, text: str) -> Dict[str, float]:
        """Classify text by disaster type using keyword matching"""
        
        text_lower = text.lower()
        disaster_scores = {}
        
        for disaster_type, keywords in self.disaster_keywords.items():
            score = 0
            for keyword in keywords:
                if keyword in text_lower:
                    # Weight longer keywords more heavily
                    score += len(keyword.split())
            
            # Normalize by text length
            disaster_scores[disaster_type] = score / max(len(text.split()), 1)
        
        return disaster_scores
    
    def extract_key_phrases(self, text: str, max_phrases: int = 10) -> List[str]:
        """Extract key phrases from text"""
        
        if not text:
            return []
        
        # Simple extraction based on capitalized words and disaster keywords
        phrases = []
        
        # Extract capitalized phrases (likely proper nouns)
        capitalized_phrases = re.findall(r'[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*', text)
        phrases.extend(capitalized_phrases[:5])
        
        # Extract disaster-related phrases
        text_lower = text.lower()
        for disaster_type, keywords in self.disaster_keywords.items():
            for keyword in keywords:
                if keyword in text_lower:
                    phrases.append(keyword)
        
        # Remove duplicates and limit
        unique_phrases = list(dict.fromkeys(phrases))
        return unique_phrases[:max_phrases]
    
    def analyze_social_media_posts(self, posts: List[Dict]) -> Dict:
        """Analyze a collection of social media posts"""
        
        if not posts:
            return self._empty_analysis_result()
        
        analysis_results = {
            'total_posts': len(posts),
            'sentiment_distribution': {'positive': 0, 'negative': 0, 'neutral': 0},
            'disaster_mentions': {},
            'key_phrases': [],
            'urgency_level': 'Low',
            'trending_topics': [],
            'geographic_mentions': [],
            'time_analysis': {}
        }
        
        all_sentiments = []
        all_disaster_scores = {}
        all_phrases = []
        
        for post in posts:
            text = post.get('text', '')
            
            # Sentiment analysis
            sentiment = self.analyze_text_sentiment(text)
            all_sentiments.append(sentiment)
            
            # Disaster classification
            disaster_scores = self.classify_disaster_type(text)
            for disaster, score in disaster_scores.items():
                if disaster not in all_disaster_scores:
                    all_disaster_scores[disaster] = []
                all_disaster_scores[disaster].append(score)
            
            # Key phrase extraction
            phrases = self.extract_key_phrases(text)
            all_phrases.extend(phrases)
        
        # Aggregate sentiment
        if all_sentiments:
            avg_compound = np.mean([s.get('compound', 0.0) for s in all_sentiments])
            pos_ratio = np.mean([s.get('pos', s.get('positive', 0.0)) for s in all_sentiments])
            neg_ratio = np.mean([s.get('neg', s.get('negative', 0.0)) for s in all_sentiments])
            neu_ratio = np.mean([s.get('neu', s.get('neutral', 1.0)) for s in all_sentiments])
            
            analysis_results['sentiment_distribution'] = {
                'positive': round(pos_ratio * 100, 1),
                'negative': round(neg_ratio * 100, 1),
                'neutral': round(neu_ratio * 100, 1)
            }
        
        # Aggregate disaster mentions
        for disaster, scores in all_disaster_scores.items():
            if scores:
                avg_score = np.mean(scores)
                analysis_results['disaster_mentions'][disaster] = round(avg_score * 100, 1)
        
        # Top phrases
        phrase_counts = {}
        for phrase in all_phrases:
            phrase_counts[phrase] = phrase_counts.get(phrase, 0) + 1
        
        analysis_results['key_phrases'] = sorted(
            phrase_counts.items(), 
            key=lambda x: x[1], 
            reverse=True
        )[:10]
        
        # Determine urgency level
        analysis_results['urgency_level'] = self._calculate_urgency_level(
            analysis_results['sentiment_distribution'],
            analysis_results['disaster_mentions']
        )
        
        return analysis_results
    
    def _calculate_urgency_level(self, sentiment_dist: Dict, disaster_mentions: Dict) -> str:
        """Calculate urgency level based on sentiment and disaster mentions"""
        
        negative_sentiment = sentiment_dist.get('negative', 0)
        max_disaster_score = max(disaster_mentions.values()) if disaster_mentions else 0
        
        if negative_sentiment > 60 or max_disaster_score > 50:
            return 'Critical'
        elif negative_sentiment > 40 or max_disaster_score > 30:
            return 'High'
        elif negative_sentiment > 20 or max_disaster_score > 15:
            return 'Medium'
        else:
            return 'Low'
    
    def generate_sample_social_media_data(self, count: int = 50) -> List[Dict]:
        """Generate sample social media posts for demonstration"""
        
        sample_posts = [
            {"text": "Severe flooding in downtown area. Water levels rising rapidly. Evacuation recommended!", "timestamp": "2024-01-15 10:30:00"},
            {"text": "Beautiful sunny day today! Perfect weather for outdoor activities.", "timestamp": "2024-01-15 11:00:00"},
            {"text": "Earthquake felt across the region. Magnitude 5.2. Buildings shaking but no major damage reported.", "timestamp": "2024-01-15 11:15:00"},
            {"text": "Drought conditions worsening. Farmers struggling with crop failures. Water restrictions in effect.", "timestamp": "2024-01-15 11:30:00"},
            {"text": "Wildfire spreading rapidly near residential areas. Smoke visible from miles away. Stay safe everyone!", "timestamp": "2024-01-15 11:45:00"},
            {"text": "Great weather forecast for the weekend. Planning a picnic with family.", "timestamp": "2024-01-15 12:00:00"},
            {"text": "Cyclone warning issued for coastal regions. High winds and heavy rain expected. Prepare now!", "timestamp": "2024-01-15 12:15:00"},
            {"text": "Extreme heatwave continues. Temperature reached 45°C today. Stay hydrated and avoid outdoor activities.", "timestamp": "2024-01-15 12:30:00"},
            {"text": "Community coming together to help flood victims. Amazing to see people supporting each other.", "timestamp": "2024-01-15 12:45:00"},
            {"text": "Emergency services working around the clock. Thank you to all first responders!", "timestamp": "2024-01-15 13:00:00"}
        ]
        
        # Repeat and modify posts to reach desired count
        extended_posts = []
        for i in range(count):
            base_post = sample_posts[i % len(sample_posts)]
            extended_posts.append({
                "text": base_post["text"],
                "timestamp": base_post["timestamp"],
                "user": f"user_{i+1}",
                "location": ["Mumbai", "Delhi", "Bangalore", "Chennai", "Kolkata"][i % 5]
            })
        
        return extended_posts
    
    def _empty_analysis_result(self) -> Dict:
        """Return empty analysis result structure"""
        return {
            'total_posts': 0,
            'sentiment_distribution': {'positive': 0, 'negative': 0, 'neutral': 0},
            'disaster_mentions': {},
            'key_phrases': [],
            'urgency_level': 'Low',
            'trending_topics': [],
            'geographic_mentions': [],
            'time_analysis': {}
        }
    
    def monitor_real_time_feeds(self, keywords: List[str], duration_minutes: int = 60) -> Dict:
        """Simulate real-time social media monitoring"""
        
        # Generate sample data for demonstration
        sample_posts = self.generate_sample_social_media_data(100)
        
        # Filter posts by keywords
        filtered_posts = []
        for post in sample_posts:
            text_lower = post['text'].lower()
            if any(keyword.lower() in text_lower for keyword in keywords):
                filtered_posts.append(post)
        
        # Analyze filtered posts
        analysis = self.analyze_social_media_posts(filtered_posts)
        
        # Add monitoring metadata
        analysis['monitoring_duration'] = duration_minutes
        analysis['keywords_monitored'] = keywords
        analysis['posts_found'] = len(filtered_posts)
        analysis['monitoring_status'] = 'Active' if filtered_posts else 'No matches found'
        
        return analysis
    
    def generate_alert_summary(self, analysis_result: Dict) -> str:
        """Generate human-readable alert summary"""
        
        if not analysis_result or analysis_result['total_posts'] == 0:
            return "No social media activity detected for the monitored keywords."
        
        urgency = analysis_result['urgency_level']
        total_posts = analysis_result['total_posts']
        negative_sentiment = analysis_result['sentiment_distribution']['negative']
        
        summary = f"🚨 Social Media Alert - {urgency} Urgency\n\n"
        summary += f"📊 Analyzed {total_posts} posts\n"
        summary += f"😟 {negative_sentiment}% negative sentiment detected\n\n"
        
        if analysis_result['disaster_mentions']:
            summary += "🌪️ Disaster Mentions:\n"
            for disaster, score in analysis_result['disaster_mentions'].items():
                if score > 10:
                    summary += f"  • {disaster.title()}: {score}% relevance\n"
        
        if analysis_result['key_phrases']:
            summary += f"\n🔑 Key Phrases: {', '.join([phrase[0] for phrase in analysis_result['key_phrases'][:5]])}\n"
        
        if urgency in ['Critical', 'High']:
            summary += f"\n⚠️ Immediate attention recommended due to {urgency.lower()} urgency level."
        
        return summary
