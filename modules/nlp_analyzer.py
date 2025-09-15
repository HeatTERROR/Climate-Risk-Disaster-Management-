import pandas as pd
import numpy as np
import re
from typing import Dict, List, Tuple, Optional
import streamlit as st
from textblob import TextBlob
import nltk
from collections import Counter
import requests
from datetime import datetime, timedelta

class NLPAnalyzer:
    """Natural Language Processing module for social media and news analysis"""
    
    def __init__(self):
        self.disaster_keywords = {
            'flood': ['flood', 'flooding', 'inundation', 'overflow', 'deluge', 'submersion', 'waterlogged'],
            'drought': ['drought', 'dry', 'arid', 'water shortage', 'parched', 'desiccation'],
            'wildfire': ['wildfire', 'fire', 'burn', 'blaze', 'inferno', 'conflagration', 'smoke'],
            'hurricane': ['hurricane', 'cyclone', 'typhoon', 'storm', 'wind', 'gale'],
            'earthquake': ['earthquake', 'tremor', 'seismic', 'quake', 'shake', 'fault'],
            'landslide': ['landslide', 'mudslide', 'rockfall', 'avalanche', 'debris flow']
        }
        
        self.urgency_keywords = {
            'critical': ['emergency', 'urgent', 'critical', 'immediate', 'evacuate', 'danger', 'help'],
            'high': ['warning', 'alert', 'serious', 'severe', 'major', 'significant'],
            'medium': ['concern', 'watch', 'monitor', 'caution', 'moderate'],
            'low': ['minor', 'slight', 'small', 'light', 'minimal']
        }
        
        self.emotion_keywords = {
            'fear': ['scared', 'afraid', 'terrified', 'panic', 'worried', 'anxious'],
            'anger': ['angry', 'furious', 'outraged', 'frustrated', 'mad'],
            'sadness': ['sad', 'devastated', 'heartbroken', 'tragic', 'loss'],
            'hope': ['hope', 'optimistic', 'recovery', 'rebuild', 'support']
        }
        
        # Download required NLTK data
        self._download_nltk_data()
    
    def _download_nltk_data(self):
        """Download required NLTK datasets"""
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt', quiet=True)
        
        try:
            nltk.data.find('corpora/stopwords')
        except LookupError:
            nltk.download('stopwords', quiet=True)
    
    def preprocess_text(self, text: str) -> str:
        """Clean and preprocess text data"""
        if not isinstance(text, str):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove mentions and hashtags (but keep the content)
        text = re.sub(r'@\w+', '', text)
        text = re.sub(r'#(\w+)', r'\1', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^\w\s.,!?-]', '', text)
        
        return text
    
    def detect_disaster_type(self, text: str) -> Dict[str, float]:
        """Detect disaster types mentioned in text"""
        text_processed = self.preprocess_text(text)
        disaster_scores = {}
        
        for disaster_type, keywords in self.disaster_keywords.items():
            score = 0
            for keyword in keywords:
                # Count occurrences and weight by keyword importance
                count = text_processed.count(keyword)
                if count > 0:
                    score += count * (len(keyword) / 10)  # Longer keywords get higher weight
            
            disaster_scores[disaster_type] = round(score, 2)
        
        return disaster_scores
    
    def assess_urgency_level(self, text: str) -> Tuple[str, float]:
        """Assess urgency level of the text content"""
        text_processed = self.preprocess_text(text)
        urgency_scores = {}
        
        for level, keywords in self.urgency_keywords.items():
            score = 0
            for keyword in keywords:
                count = text_processed.count(keyword)
                if count > 0:
                    score += count
            urgency_scores[level] = score
        
        # Determine highest urgency level
        if urgency_scores['critical'] > 0:
            return 'critical', urgency_scores['critical']
        elif urgency_scores['high'] > 0:
            return 'high', urgency_scores['high']
        elif urgency_scores['medium'] > 0:
            return 'medium', urgency_scores['medium']
        elif urgency_scores['low'] > 0:
            return 'low', urgency_scores['low']
        else:
            return 'none', 0.0
    
    def analyze_sentiment(self, text: str) -> Dict[str, float]:
        """Analyze sentiment of text using TextBlob"""
        try:
            blob = TextBlob(text)
            
            sentiment_analysis = {
                'polarity': round(blob.sentiment.polarity, 3),  # -1 to 1
                'subjectivity': round(blob.sentiment.subjectivity, 3),  # 0 to 1
            }
            
            # Classify polarity
            if sentiment_analysis['polarity'] > 0.1:
                sentiment_analysis['classification'] = 'positive'
            elif sentiment_analysis['polarity'] < -0.1:
                sentiment_analysis['classification'] = 'negative'
            else:
                sentiment_analysis['classification'] = 'neutral'
            
            return sentiment_analysis
            
        except Exception as e:
            st.warning(f"Sentiment analysis error: {str(e)}")
            return {'polarity': 0.0, 'subjectivity': 0.0, 'classification': 'neutral'}
    
    def extract_emotions(self, text: str) -> Dict[str, int]:
        """Extract emotional indicators from text"""
        text_processed = self.preprocess_text(text)
        emotion_scores = {}
        
        for emotion, keywords in self.emotion_keywords.items():
            score = 0
            for keyword in keywords:
                score += text_processed.count(keyword)
            emotion_scores[emotion] = score
        
        return emotion_scores
    
    def extract_locations(self, text: str) -> List[str]:
        """Extract potential location mentions from text"""
        # Simple location extraction using capitalized words
        # In a real implementation, you'd use NER (Named Entity Recognition)
        
        words = text.split()
        potential_locations = []
        
        for word in words:
            # Remove punctuation
            clean_word = re.sub(r'[^\w]', '', word)
            
            # Check if word is capitalized and not at sentence start
            if (clean_word and clean_word[0].isupper() and 
                len(clean_word) > 2 and clean_word.isalpha()):
                potential_locations.append(clean_word)
        
        # Remove common words that aren't locations
        common_words = {'The', 'This', 'That', 'And', 'But', 'Or', 'So', 'Yet', 'For'}
        locations = [loc for loc in potential_locations if loc not in common_words]
        
        return list(set(locations))  # Remove duplicates
    
    def analyze_social_media_post(self, post_text: str, 
                                 post_metadata: Dict = None) -> Dict:
        """Comprehensive analysis of a social media post"""
        analysis = {
            'timestamp': datetime.now(),
            'original_text': post_text,
            'processed_text': self.preprocess_text(post_text)
        }
        
        # Add metadata if provided
        if post_metadata:
            analysis['metadata'] = post_metadata
        
        # Disaster detection
        disaster_scores = self.detect_disaster_type(post_text)
        analysis['disaster_detection'] = disaster_scores
        
        # Find dominant disaster type
        if disaster_scores:
            max_disaster = max(disaster_scores, key=disaster_scores.get)
            if disaster_scores[max_disaster] > 0:
                analysis['primary_disaster'] = max_disaster
                analysis['disaster_confidence'] = disaster_scores[max_disaster]
        
        # Urgency assessment
        urgency_level, urgency_score = self.assess_urgency_level(post_text)
        analysis['urgency'] = {
            'level': urgency_level,
            'score': urgency_score
        }
        
        # Sentiment analysis
        sentiment = self.analyze_sentiment(post_text)
        analysis['sentiment'] = sentiment
        
        # Emotion extraction
        emotions = self.extract_emotions(post_text)
        analysis['emotions'] = emotions
        
        # Location extraction
        locations = self.extract_locations(post_text)
        analysis['mentioned_locations'] = locations
        
        # Calculate overall risk indicator
        risk_score = 0
        if urgency_level == 'critical':
            risk_score += 40
        elif urgency_level == 'high':
            risk_score += 25
        elif urgency_level == 'medium':
            risk_score += 15
        
        # Add disaster confidence to risk score
        if 'disaster_confidence' in analysis:
            risk_score += min(analysis['disaster_confidence'] * 10, 30)
        
        # Negative sentiment increases risk
        if sentiment['classification'] == 'negative':
            risk_score += abs(sentiment['polarity']) * 20
        
        analysis['risk_indicator'] = min(risk_score, 100)
        
        return analysis
    
    def analyze_news_article(self, article_text: str, 
                           article_metadata: Dict = None) -> Dict:
        """Analyze news article for disaster-related content"""
        # Similar to social media analysis but with different weights
        analysis = self.analyze_social_media_post(article_text, article_metadata)
        
        # News articles are generally more reliable, so increase confidence
        if 'disaster_confidence' in analysis:
            analysis['disaster_confidence'] *= 1.5
        
        # News articles are typically more factual
        analysis['source_type'] = 'news'
        analysis['reliability_score'] = 0.8  # Higher than social media
        
        return analysis
    
    def batch_analyze_texts(self, texts: List[str], 
                          text_types: List[str] = None) -> pd.DataFrame:
        """Analyze multiple texts and return results as DataFrame"""
        results = []
        
        for i, text in enumerate(texts):
            text_type = text_types[i] if text_types else 'social_media'
            
            if text_type == 'news':
                analysis = self.analyze_news_article(text)
            else:
                analysis = self.analyze_social_media_post(text)
            
            # Flatten the analysis for DataFrame
            flat_result = {
                'text_id': i,
                'original_text': text,
                'text_type': text_type,
                'primary_disaster': analysis.get('primary_disaster', 'none'),
                'disaster_confidence': analysis.get('disaster_confidence', 0),
                'urgency_level': analysis['urgency']['level'],
                'urgency_score': analysis['urgency']['score'],
                'sentiment_polarity': analysis['sentiment']['polarity'],
                'sentiment_classification': analysis['sentiment']['classification'],
                'risk_indicator': analysis['risk_indicator'],
                'mentioned_locations': ', '.join(analysis['mentioned_locations'])
            }
            
            # Add emotion scores
            for emotion, score in analysis['emotions'].items():
                flat_result[f'emotion_{emotion}'] = score
            
            results.append(flat_result)
        
        return pd.DataFrame(results)
    
    def generate_alert_from_analysis(self, analysis_results: pd.DataFrame,
                                   risk_threshold: float = 60) -> List[Dict]:
        """Generate alerts based on NLP analysis results"""
        alerts = []
        
        # Filter high-risk posts
        high_risk_posts = analysis_results[
            analysis_results['risk_indicator'] >= risk_threshold
        ]
        
        for _, post in high_risk_posts.iterrows():
            alert = {
                'alert_id': f"nlp_alert_{post['text_id']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                'source': 'nlp_analysis',
                'timestamp': datetime.now(),
                'risk_score': post['risk_indicator'],
                'disaster_type': post['primary_disaster'],
                'urgency_level': post['urgency_level'],
                'locations': post['mentioned_locations'].split(', ') if post['mentioned_locations'] else [],
                'sentiment': post['sentiment_classification'],
                'original_text': post['original_text'][:200] + '...' if len(post['original_text']) > 200 else post['original_text']
            }
            alerts.append(alert)
        
        return alerts
    
    def summarize_social_trends(self, analysis_results: pd.DataFrame) -> Dict:
        """Summarize trends from social media analysis"""
        if len(analysis_results) == 0:
            return {}
        
        summary = {
            'total_posts_analyzed': len(analysis_results),
            'analysis_timestamp': datetime.now()
        }
        
        # Disaster type distribution
        disaster_counts = analysis_results['primary_disaster'].value_counts().to_dict()
        summary['disaster_mentions'] = disaster_counts
        
        # Urgency level distribution
        urgency_counts = analysis_results['urgency_level'].value_counts().to_dict()
        summary['urgency_distribution'] = urgency_counts
        
        # Sentiment distribution
        sentiment_counts = analysis_results['sentiment_classification'].value_counts().to_dict()
        summary['sentiment_distribution'] = sentiment_counts
        
        # High-risk posts
        high_risk_count = len(analysis_results[analysis_results['risk_indicator'] >= 60])
        summary['high_risk_posts'] = high_risk_count
        summary['high_risk_percentage'] = round((high_risk_count / len(analysis_results)) * 100, 2)
        
        # Most mentioned locations
        all_locations = []
        for locations_str in analysis_results['mentioned_locations']:
            if locations_str:
                all_locations.extend(locations_str.split(', '))
        
        location_counts = Counter(all_locations)
        summary['top_locations'] = dict(location_counts.most_common(10))
        
        # Average risk score
        summary['average_risk_score'] = round(analysis_results['risk_indicator'].mean(), 2)
        
        return summary
    
    def generate_sample_social_data(self, num_posts: int = 50) -> List[str]:
        """Generate sample social media posts for testing"""
        sample_posts = [
            "Major flooding in downtown area! Water levels rising rapidly. #flood #emergency",
            "Wildfire approaching residential areas. Evacuation orders issued for zones A and B.",
            "Earthquake felt across the region. Magnitude 6.2 reported by seismic center.",
            "Drought conditions worsening. Water restrictions now in effect citywide.",
            "Hurricane making landfall. Winds up to 120 mph. Stay indoors!",
            "Beautiful sunny day at the beach. Perfect weather for vacation!",
            "Traffic jam on Highway 101 due to construction work.",
            "New restaurant opening downtown next week. Great food!",
            "Landslide blocks mountain road after heavy rains. Alternative routes advised.",
            "Fire department responding to brush fire near residential area.",
            "Water shortage affecting thousands of residents in rural areas.",
            "Storm warning issued for coastal regions. High winds expected.",
            "Mudslide damages several homes after overnight rainfall.",
            "Emergency services on high alert due to severe weather conditions.",
            "Residents evacuated as river levels continue to rise.",
            "Smoke visible from forest fire burning in national park.",
            "Seismic activity detected. Minor tremors felt in surrounding areas.",
            "Flash flood warning issued for low-lying areas near river.",
            "Wildfire containment efforts ongoing. Firefighters working around the clock.",
            "Drought emergency declared. Water conservation measures mandatory."
        ]
        
        # Repeat and shuffle to reach desired number
        import random
        extended_posts = (sample_posts * (num_posts // len(sample_posts) + 1))[:num_posts]
        random.shuffle(extended_posts)
        
        return extended_posts
