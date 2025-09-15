import pandas as pd
import numpy as np
import cv2
from PIL import Image, ImageEnhance
from typing import Dict, List, Optional, Tuple
import streamlit as st
from datetime import datetime
import base64
import io

# Handle TensorFlow import gracefully
try:
    import tensorflow as tf
    from tensorflow.keras.applications import ResNet50
    from tensorflow.keras.preprocessing import image
    from tensorflow.keras.applications.resnet50 import preprocess_input, decode_predictions
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    # Define dummy functions for fallback
    ResNet50 = None
    preprocess_input = None
    decode_predictions = None

class ComputerVision:
    """Computer vision module for satellite and drone image analysis"""
    
    def __init__(self):
        self.model = None
        self.load_pretrained_model()
        
        # NDVI thresholds for vegetation health
        self.ndvi_thresholds = {
            'water': (-1, 0),
            'bare_soil': (0, 0.2),
            'sparse_vegetation': (0.2, 0.4),
            'moderate_vegetation': (0.4, 0.6),
            'dense_vegetation': (0.6, 1)
        }
        
        # Disaster detection patterns
        self.disaster_patterns = {
            'flood': {
                'water_threshold': 0.3,
                'change_threshold': 0.5
            },
            'drought': {
                'ndvi_threshold': 0.2,
                'change_threshold': -0.3
            },
            'wildfire': {
                'burn_threshold': 0.1,
                'smoke_threshold': 0.4
            }
        }
    
    def load_pretrained_model(self):
        """Load pre-trained ResNet50 model for image classification"""
        if not TENSORFLOW_AVAILABLE:
            self.model = None
            return
            
        try:
            self.model = ResNet50(weights='imagenet')
        except Exception as e:
            self.model = None
    
    def calculate_ndvi(self, red_band: np.ndarray, nir_band: np.ndarray) -> np.ndarray:
        """Calculate Normalized Difference Vegetation Index (NDVI)"""
        # Avoid division by zero
        denominator = nir_band + red_band
        denominator = np.where(denominator == 0, 0.001, denominator)
        
        ndvi = (nir_band - red_band) / denominator
        
        # Clip values to valid NDVI range
        ndvi = np.clip(ndvi, -1, 1)
        
        return ndvi
    
    def analyze_vegetation_health(self, ndvi_array: np.ndarray) -> Dict:
        """Analyze vegetation health from NDVI values"""
        total_pixels = ndvi_array.size
        
        health_stats = {}
        for category, (min_val, max_val) in self.ndvi_thresholds.items():
            mask = (ndvi_array >= min_val) & (ndvi_array < max_val)
            pixel_count = np.sum(mask)
            percentage = (pixel_count / total_pixels) * 100
            health_stats[category] = {
                'pixel_count': int(pixel_count),
                'percentage': round(percentage, 2)
            }
        
        # Overall health score
        vegetation_pixels = (ndvi_array >= 0.2).sum()
        healthy_vegetation = (ndvi_array >= 0.4).sum()
        
        if vegetation_pixels > 0:
            health_score = (healthy_vegetation / vegetation_pixels) * 100
        else:
            health_score = 0
        
        return {
            'category_breakdown': health_stats,
            'overall_health_score': round(health_score, 2),
            'average_ndvi': round(np.mean(ndvi_array), 3),
            'vegetation_coverage': round((vegetation_pixels / total_pixels) * 100, 2)
        }
    
    def detect_water_bodies(self, image_array: np.ndarray, 
                           water_threshold: float = 0.3) -> Tuple[np.ndarray, Dict]:
        """Detect water bodies in satellite imagery"""
        # Convert to grayscale if needed
        if len(image_array.shape) == 3:
            gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
        else:
            gray = image_array
        
        # Normalize image
        normalized = gray.astype(np.float32) / 255.0
        
        # Water typically appears dark in most satellite bands
        water_mask = normalized < water_threshold
        
        # Apply morphological operations to clean up the mask
        kernel = np.ones((3, 3), np.uint8)
        water_mask = cv2.morphologyEx(water_mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
        water_mask = cv2.morphologyEx(water_mask, cv2.MORPH_OPEN, kernel)
        
        # Calculate statistics
        total_pixels = image_array.shape[0] * image_array.shape[1]
        water_pixels = np.sum(water_mask)
        water_percentage = (water_pixels / total_pixels) * 100
        
        stats = {
            'water_pixels': int(water_pixels),
            'total_pixels': int(total_pixels),
            'water_percentage': round(water_percentage, 2),
            'threshold_used': water_threshold
        }
        
        return water_mask, stats
    
    def detect_flood_areas(self, before_image: np.ndarray, 
                          after_image: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """Detect flood areas by comparing before and after images"""
        # Detect water in both images
        water_before, stats_before = self.detect_water_bodies(before_image)
        water_after, stats_after = self.detect_water_bodies(after_image)
        
        # Find new water areas (flood)
        flood_mask = (water_after == 1) & (water_before == 0)
        
        # Calculate flood statistics
        flood_pixels = np.sum(flood_mask)
        total_pixels = before_image.shape[0] * before_image.shape[1]
        flood_percentage = (flood_pixels / total_pixels) * 100
        
        # Calculate change in water coverage
        water_change = stats_after['water_percentage'] - stats_before['water_percentage']
        
        flood_stats = {
            'flood_pixels': int(flood_pixels),
            'flood_percentage': round(flood_percentage, 2),
            'water_change_percentage': round(water_change, 2),
            'before_water_coverage': stats_before['water_percentage'],
            'after_water_coverage': stats_after['water_percentage']
        }
        
        return flood_mask, flood_stats
    
    def detect_burn_scars(self, image_array: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """Detect burn scars from wildfire damage"""
        # Convert to HSV for better color analysis
        if len(image_array.shape) == 3:
            hsv = cv2.cvtColor(image_array, cv2.COLOR_RGB2HSV)
        else:
            # If grayscale, create a simple threshold
            gray = image_array
            burn_mask = gray < 50  # Very dark areas likely burned
            
            burn_pixels = np.sum(burn_mask)
            total_pixels = image_array.size
            burn_percentage = (burn_pixels / total_pixels) * 100
            
            stats = {
                'burn_pixels': int(burn_pixels),
                'burn_percentage': round(burn_percentage, 2),
                'severity': 'moderate' if burn_percentage > 10 else 'low'
            }
            
            return burn_mask.astype(np.uint8), stats
        
        # Define burn scar color ranges in HSV
        # Burn scars typically appear as dark brown/black areas
        lower_burn = np.array([0, 0, 0])
        upper_burn = np.array([180, 255, 80])
        
        burn_mask = cv2.inRange(hsv, lower_burn, upper_burn)
        
        # Clean up the mask
        kernel = np.ones((5, 5), np.uint8)
        burn_mask = cv2.morphologyEx(burn_mask, cv2.MORPH_CLOSE, kernel)
        burn_mask = cv2.morphologyEx(burn_mask, cv2.MORPH_OPEN, kernel)
        
        # Calculate statistics
        burn_pixels = np.sum(burn_mask > 0)
        total_pixels = image_array.shape[0] * image_array.shape[1]
        burn_percentage = (burn_pixels / total_pixels) * 100
        
        # Determine severity
        if burn_percentage > 30:
            severity = 'severe'
        elif burn_percentage > 10:
            severity = 'moderate'
        else:
            severity = 'low'
        
        stats = {
            'burn_pixels': int(burn_pixels),
            'burn_percentage': round(burn_percentage, 2),
            'severity': severity
        }
        
        return burn_mask, stats
    
    def analyze_drought_conditions(self, ndvi_current: np.ndarray, 
                                 ndvi_historical: np.ndarray = None) -> Dict:
        """Analyze drought conditions using NDVI analysis"""
        # Current vegetation health
        health_analysis = self.analyze_vegetation_health(ndvi_current)
        
        drought_indicators = {
            'current_health_score': health_analysis['overall_health_score'],
            'vegetation_coverage': health_analysis['vegetation_coverage'],
            'average_ndvi': health_analysis['average_ndvi']
        }
        
        # Compare with historical data if available
        if ndvi_historical is not None:
            historical_health = self.analyze_vegetation_health(ndvi_historical)
            
            ndvi_change = health_analysis['average_ndvi'] - historical_health['average_ndvi']
            coverage_change = health_analysis['vegetation_coverage'] - historical_health['vegetation_coverage']
            
            drought_indicators.update({
                'ndvi_change': round(ndvi_change, 3),
                'coverage_change': round(coverage_change, 2),
                'historical_comparison': 'available'
            })
            
            # Determine drought severity based on changes
            if ndvi_change < -0.3 or coverage_change < -20:
                severity = 'severe'
            elif ndvi_change < -0.2 or coverage_change < -10:
                severity = 'moderate'
            elif ndvi_change < -0.1 or coverage_change < -5:
                severity = 'mild'
            else:
                severity = 'none'
            
            drought_indicators['drought_severity'] = severity
        else:
            # Base assessment on current conditions only
            if health_analysis['overall_health_score'] < 30:
                severity = 'severe'
            elif health_analysis['overall_health_score'] < 50:
                severity = 'moderate'
            elif health_analysis['overall_health_score'] < 70:
                severity = 'mild'
            else:
                severity = 'none'
            
            drought_indicators['drought_severity'] = severity
            drought_indicators['historical_comparison'] = 'not_available'
        
        return drought_indicators
    
    def classify_land_cover(self, image_array: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """Classify land cover types in satellite imagery"""
        # Simple land cover classification based on color/intensity
        if len(image_array.shape) == 3:
            # Convert to different color spaces for analysis
            hsv = cv2.cvtColor(image_array, cv2.COLOR_RGB2HSV)
            gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
        else:
            gray = image_array
            hsv = cv2.cvtColor(cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB), cv2.COLOR_RGB2HSV)
        
        # Initialize classification mask
        height, width = gray.shape
        classification = np.zeros((height, width), dtype=np.uint8)
        
        # Define classification rules (simplified)
        # 0: Water, 1: Urban, 2: Vegetation, 3: Bare soil, 4: Cloud
        
        # Water (dark, low intensity)
        water_mask = gray < 50
        classification[water_mask] = 0
        
        # Urban areas (medium intensity, low vegetation)
        urban_mask = (gray > 100) & (gray < 180) & (hsv[:,:,1] < 100)
        classification[urban_mask] = 1
        
        # Vegetation (green areas)
        if len(image_array.shape) == 3:
            green_mask = (image_array[:,:,1] > image_array[:,:,0]) & (image_array[:,:,1] > image_array[:,:,2])
            classification[green_mask] = 2
        
        # Clouds (very bright)
        cloud_mask = gray > 200
        classification[cloud_mask] = 4
        
        # Everything else is bare soil
        other_mask = classification == 0
        classification[other_mask & ~water_mask & ~urban_mask & ~cloud_mask] = 3
        
        # Calculate statistics
        total_pixels = height * width
        class_names = ['Water', 'Urban', 'Vegetation', 'Bare Soil', 'Cloud']
        
        stats = {}
        for i, name in enumerate(class_names):
            pixel_count = np.sum(classification == i)
            percentage = (pixel_count / total_pixels) * 100
            stats[name.lower()] = {
                'pixel_count': int(pixel_count),
                'percentage': round(percentage, 2)
            }
        
        return classification, stats
    
    def process_satellite_image(self, image_path: str) -> Dict:
        """Comprehensive analysis of satellite image"""
        try:
            # Load image
            if isinstance(image_path, str):
                image_array = cv2.imread(image_path)
                image_array = cv2.cvtColor(image_array, cv2.COLOR_BGR2RGB)
            else:
                image_array = np.array(image_path)
            
            results = {
                'image_shape': image_array.shape,
                'processing_timestamp': pd.Timestamp.now()
            }
            
            # Land cover classification
            land_cover_result = self._fallback_land_cover_classification(image_array)
            results['land_cover'] = land_cover_result
            
            # Water body detection
            water_mask, water_stats = self.detect_water_bodies(image_array)
            results['water_analysis'] = water_stats
            
            # If we can estimate NDVI (simplified for RGB images)
            if len(image_array.shape) == 3:
                # Simplified NDVI calculation using red and green bands
                red = image_array[:,:,0].astype(float)
                green = image_array[:,:,1].astype(float)
                pseudo_ndvi = self.calculate_ndvi(red, green)
                
                vegetation_health = self.analyze_vegetation_health(pseudo_ndvi)
                results['vegetation_health'] = vegetation_health
                
                drought_analysis = self.analyze_drought_conditions(pseudo_ndvi)
                results['drought_analysis'] = drought_analysis
            
            # Burn scar detection
            burn_mask, burn_stats = self.detect_burn_scars(image_array)
            results['burn_analysis'] = burn_stats
            
            return results
            
        except Exception as e:
            st.error(f"Error processing satellite image: {str(e)}")
            return None
    
    def generate_change_detection_report(self, before_results: Dict, 
                                       after_results: Dict) -> Dict:
        """Generate change detection report between two time periods"""
        if not before_results or not after_results:
            return None
        
        change_report = {
            'analysis_period': {
                'before': before_results.get('processing_timestamp'),
                'after': after_results.get('processing_timestamp')
            }
        }
        
        # Land cover changes
        both_results = [before_results, after_results]
        if all('land_cover' in result for result in both_results):
            land_cover_changes = {}
            for category in before_results['land_cover']:
                before_pct = before_results['land_cover'][category]['percentage']
                after_pct = after_results['land_cover'][category]['percentage']
                change = after_pct - before_pct
                
                land_cover_changes[category] = {
                    'before_percentage': before_pct,
                    'after_percentage': after_pct,
                    'change_percentage': round(change, 2)
                }
            
            change_report['land_cover_changes'] = land_cover_changes
        
        # Water coverage changes
        if 'water_analysis' in before_results and 'water_analysis' in after_results:
            water_change = (after_results['water_analysis']['water_percentage'] - 
                           before_results['water_analysis']['water_percentage'])
            
            change_report['water_change'] = {
                'before_coverage': before_results['water_analysis']['water_percentage'],
                'after_coverage': after_results['water_analysis']['water_percentage'],
                'change_percentage': round(water_change, 2)
            }
        
        # Vegetation health changes
        if 'vegetation_health' in before_results and 'vegetation_health' in after_results:
            health_change = (after_results['vegetation_health']['overall_health_score'] - 
                            before_results['vegetation_health']['overall_health_score'])
            
            change_report['vegetation_change'] = {
                'before_health_score': before_results['vegetation_health']['overall_health_score'],
                'after_health_score': after_results['vegetation_health']['overall_health_score'],
                'health_change': round(health_change, 2)
            }
        
        return change_report
